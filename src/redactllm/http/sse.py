"""Restoring placeholders in server-sent-event streams (OpenAI, Anthropic, Gemini)."""

from __future__ import annotations

import codecs
import copy
import json
import logging
from typing import Any, Callable, Dict, List, Optional, Tuple

from ..core.vault import StreamRestorer, Vault
from .payloads import restore_json

logger = logging.getLogger("redactllm")


class SSEProcessor:
    """Rewrites a server-sent-events stream, restoring placeholders in text deltas.

    Text that might be the start of a placeholder is held back (a few characters) until the next
    delta for the same field, and flushed before that field's terminal event, so the client never
    sees a broken placeholder and never loses text.
    """

    def __init__(self, fam: str, vault: Vault):
        self.fam = fam
        self.vault = vault
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._buf = ""
        self._restorers: Dict[tuple, StreamRestorer] = {}
        self._templates: Dict[tuple, Tuple[Optional[str], dict]] = {}

    # ------------------------------------------------------------------ plumbing

    def _r(self, key: tuple, json_text: bool = False) -> StreamRestorer:
        r = self._restorers.get(key)
        if r is None:
            r = self._restorers[key] = StreamRestorer(self.vault, json_text=json_text)
        return r

    def _pending_keys(self, pred: Callable[[tuple], bool] = lambda k: True) -> List[tuple]:
        return [k for k, r in self._restorers.items() if r.pending and pred(k)]

    def feed(self, chunk: bytes) -> bytes:
        self._buf += self._decoder.decode(chunk).replace("\r\n", "\n")
        out: List[str] = []
        while "\n\n" in self._buf:
            block, self._buf = self._buf.split("\n\n", 1)
            out.append(self._block(block))
        return "".join(out).encode("utf-8")

    def finish(self) -> bytes:
        self._buf += self._decoder.decode(b"", final=True)
        out: List[str] = []
        if self._buf.strip():
            out.append(self._block(self._buf.rstrip("\n")))
        self._buf = ""
        out.extend(self._synthetic(k) for k in self._pending_keys())
        return "".join(out).encode("utf-8")

    @staticmethod
    def _encode(event: Optional[str], data: str, other: List[str]) -> str:
        lines = list(other)
        if event is not None and not any(line.startswith("event:") for line in lines):
            lines.insert(0, f"event: {event}")
        lines.extend(f"data: {line}" for line in data.split("\n"))
        return "\n".join(lines) + "\n\n"

    def _block(self, block: str) -> str:
        if not block.strip():
            return block + "\n\n"
        data_lines, other = [], []
        for line in block.split("\n"):
            if line.startswith("data:"):
                data_lines.append(line[5:][1:] if line[5:6] == " " else line[5:])
            else:
                other.append(line)
        if not data_lines:
            return block + "\n\n"
        data = "\n".join(data_lines)
        if data.strip() == "[DONE]":
            flushed = "".join(self._synthetic(k) for k in self._pending_keys())
            return flushed + block + "\n\n"
        try:
            obj = json.loads(data)
        except ValueError:
            return block + "\n\n"
        try:
            before, obj = self._process(obj)
        except Exception:  # never break the stream; emit the original event
            logger.exception("redactllm: failed to process a stream event")
            return block + "\n\n"
        new_data = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
        return "".join(before) + self._encode(None, new_data, other)

    def _synthetic(self, key: tuple) -> str:
        """An extra delta event carrying held-back text for ``key``."""
        text = self._restorers[key].flush()
        tmpl = self._templates.get(key)
        if not text or tmpl is None:
            return ""
        event, obj = tmpl
        obj = copy.deepcopy(obj)
        self._set_delta(key, obj, text)
        return self._encode(event, json.dumps(obj, ensure_ascii=False, separators=(",", ":")), [])

    # ------------------------------------------------------------------ per-format logic

    def _process(self, obj: Any) -> Tuple[List[str], Any]:
        if not isinstance(obj, dict):
            return [], obj
        handler = {
            "openai_chat": self._chat,
            "openai_completions": self._chat,
            "openai_responses": self._responses,
            "anthropic": self._anthropic,
            "gemini": self._gemini,
        }.get(self.fam)
        if handler is None:
            return [], restore_json(obj, self.vault)
        return handler(obj)

    def _set_delta(self, key: tuple, obj: dict, text: str) -> None:
        kind = key[0]
        if kind == "chat_content":
            obj["choices"] = [{"index": key[1], "delta": {"content": text}, "finish_reason": None}]
        elif kind == "chat_tool":
            obj["choices"] = [
                {
                    "index": key[1],
                    "finish_reason": None,
                    "delta": {"tool_calls": [{"index": key[2], "function": {"arguments": text}}]},
                }
            ]
        elif kind == "resp":
            obj["delta"] = text
        elif kind in ("anth_text", "anth_json"):
            obj["delta"] = (
                {"type": "text_delta", "text": text}
                if kind == "anth_text"
                else {"type": "input_json_delta", "partial_json": text}
            )
        elif kind == "gem":
            obj["candidates"] = [{"index": key[1], "content": {"role": "model", "parts": [{"text": text}]}}]

    # OpenAI Chat Completions (and legacy completions)
    def _chat(self, obj: dict) -> Tuple[List[str], dict]:
        base = {k: v for k, v in obj.items() if k not in ("choices", "usage")}
        for ch in obj.get("choices") or []:
            if not isinstance(ch, dict):
                continue
            idx = ch.get("index", 0)
            delta = ch.get("delta")
            if isinstance(delta, dict):
                for field in ("content", "refusal"):
                    if isinstance(delta.get(field), str):
                        key = ("chat_content", idx) if field == "content" else ("chat_refusal", idx)
                        delta[field] = self._r(key).feed(delta[field])
                        self._templates[key] = (None, dict(base))
                for tc in delta.get("tool_calls") or []:
                    fn = tc.get("function") if isinstance(tc, dict) else None
                    if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                        key = ("chat_tool", idx, tc.get("index", 0))
                        fn["arguments"] = self._r(key, json_text=True).feed(fn["arguments"])
                        self._templates[key] = (None, dict(base))
            if isinstance(ch.get("text"), str):  # legacy completions
                key = ("chat_text", idx)
                ch["text"] = self._r(key).feed(ch["text"])
            if ch.get("finish_reason"):
                delta = ch.setdefault("delta", {}) if "delta" in ch or "text" not in ch else None
                for key in self._pending_keys(lambda k, idx=idx: len(k) > 1 and k[1] == idx):
                    left = self._restorers[key].flush()
                    if key[0] == "chat_text":
                        ch["text"] = ch.get("text", "") + left
                    elif key[0] in ("chat_content", "chat_refusal") and delta is not None:
                        field = "content" if key[0] == "chat_content" else "refusal"
                        delta[field] = (delta.get(field) or "") + left
                    elif key[0] == "chat_tool" and delta is not None:
                        calls = delta.setdefault("tool_calls", [])
                        target = next((c for c in calls if c.get("index", 0) == key[2]), None)
                        if target is None:
                            calls.append({"index": key[2], "function": {"arguments": left}})
                        else:
                            fn = target.setdefault("function", {})
                            fn["arguments"] = (fn.get("arguments") or "") + left
        return [], obj

    # OpenAI Responses API
    def _responses(self, obj: dict) -> Tuple[List[str], dict]:
        etype = obj.get("type", "")
        if etype.endswith(".delta") and isinstance(obj.get("delta"), str):
            key = ("resp", etype, obj.get("item_id"), obj.get("output_index"), obj.get("content_index"))
            obj["delta"] = self._r(key, json_text="arguments" in etype).feed(obj["delta"])
            self._templates[key] = (etype, copy.deepcopy(obj))
            return [], obj
        before: List[str] = []
        if etype.endswith(".done"):
            delta_type = etype[: -len(".done")] + ".delta"
            for key in self._pending_keys(
                lambda k: k[0] == "resp" and k[1] == delta_type and k[2] == obj.get("item_id")
            ):
                before.append(self._synthetic(key))
        return before, restore_json(obj, self.vault)

    # Anthropic Messages
    def _anthropic(self, obj: dict) -> Tuple[List[str], dict]:
        etype = obj.get("type")
        if etype == "content_block_delta" and isinstance(obj.get("delta"), dict):
            d, idx = obj["delta"], obj.get("index", 0)
            if d.get("type") == "text_delta" and isinstance(d.get("text"), str):
                key = ("anth_text", idx)
                d["text"] = self._r(key).feed(d["text"])
                self._templates[key] = ("content_block_delta", copy.deepcopy(obj))
            elif d.get("type") == "input_json_delta" and isinstance(d.get("partial_json"), str):
                key = ("anth_json", idx)
                d["partial_json"] = self._r(key, json_text=True).feed(d["partial_json"])
                self._templates[key] = ("content_block_delta", copy.deepcopy(obj))
            return [], obj
        before: List[str] = []
        if etype == "content_block_stop":
            idx = obj.get("index", 0)
            before = [self._synthetic(k) for k in self._pending_keys(lambda k: k[0].startswith("anth") and k[1] == idx)]
        elif etype == "message_stop":
            before = [self._synthetic(k) for k in self._pending_keys()]
        return before, restore_json(obj, self.vault)

    # Gemini generateContent (alt=sse)
    def _gemini(self, obj: dict) -> Tuple[List[str], dict]:
        base = {k: v for k, v in obj.items() if k not in ("candidates", "usageMetadata")}
        for ci, cand in enumerate(obj.get("candidates") or []):
            if not isinstance(cand, dict):
                continue
            idx = cand.get("index", ci)
            content = cand.get("content") if isinstance(cand.get("content"), dict) else None
            parts = content.get("parts") if content and isinstance(content.get("parts"), list) else []
            for part in parts:
                if isinstance(part, dict):
                    if isinstance(part.get("text"), str):
                        key = ("gem", idx)
                        part["text"] = self._r(key).feed(part["text"])
                        self._templates[key] = (None, dict(base))
                    for k in ("functionCall", "functionResponse"):
                        if k in part:
                            part[k] = restore_json(part[k], self.vault)
            if cand.get("finishReason"):
                r = self._restorers.get(("gem", idx))
                left = r.flush() if r else ""
                if left:
                    text_parts = [p for p in parts if isinstance(p, dict) and isinstance(p.get("text"), str)]
                    if text_parts:
                        text_parts[-1]["text"] += left
                    else:
                        cand.setdefault("content", {"role": "model"}).setdefault("parts", []).append({"text": left})
        return [], obj
