"""HTTP-layer integration: transports, ``wrap()``, ``http_client()``, ``install()``.

redactllm wraps the transport of an ``httpx`` / ``httpx2`` client (the HTTP libraries the OpenAI
and Anthropic SDKs use), so it sees exactly what goes over the wire and what comes back. It does
not monkeypatch SDK methods, so it keeps working across SDK releases.
"""

from __future__ import annotations

import importlib
import json
import logging
from typing import Any, Dict, Optional, Tuple

from ..core.config import default_redactor, effective_mode, emit_audit, enabled, get_config
from ..core.redactor import Redactor, in_session
from ..core.vault import Vault
from .payloads import family, redact_payload, restore_json
from .sse import SSEProcessor

logger = logging.getLogger("redactllm")

_HOP_HEADERS = {b"content-length", b"content-encoding", b"transfer-encoding"}
_classes: Dict[str, Any] = {}


def _blocked_response(mod: Any, request: Any, exc: BaseException) -> Any:
    """``on_error="block"``: answer with a 400 instead of sending anything. SDKs turn this into
    their normal BadRequestError (and do not retry it), with a clear message."""
    body = json.dumps(
        {
            "error": {
                "type": "redactllm_blocked",
                "message": f"redactllm blocked this request because redaction failed ({type(exc).__name__}). "
                "Nothing was sent. Set redactllm.configure(on_error='passthrough') to send "
                "unredacted requests instead.",
            }
        }
    ).encode()
    return mod.Response(
        400, headers={"content-type": "application/json", "x-redactllm-blocked": "1"}, content=body, request=request
    )


def _prepare(
    redactor: Optional[Redactor], request: Any, body: bytes
) -> Tuple[Optional[bytes], Optional[tuple], Optional[BaseException]]:
    """Return (new_body or None to send unchanged, restore context or None, error)."""
    mode = effective_mode()
    if mode == "off" or request.method.upper() != "POST":
        return None, None, None
    fam = family(request.url.path)
    if fam is None or "json" not in request.headers.get("content-type", "json"):
        return None, None, None
    r = redactor or default_redactor()
    vault = r.request_vault()  # per request: one user's values can't reach another's response
    try:
        payload = json.loads(body or b"{}")
        _warn_if_stateful(fam, payload)
        new_payload, counts = redact_payload(payload, fam, r, vault)
    except Exception as exc:
        logger.exception("redactllm: redaction failed for %s", request.url.path)
        return None, None, exc
    emit_audit(
        {"direction": "request", "mode": mode, "family": fam, "url": str(request.url).split("?")[0], "counts": counts}
    )
    if mode == "detect" or (not counts and len(vault) == 0):
        return None, None, None
    new_body = json.dumps(new_payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return new_body, (fam, vault), None


_warned_stateful = False


def _warn_if_stateful(fam: str, payload: Any) -> None:
    """Placeholders from earlier requests can't be restored when the provider keeps the conversation
    and we use a fresh vault per request; say once how to fix it."""
    global _warned_stateful
    if _warned_stateful or in_session() or fam != "openai_responses" or not isinstance(payload, dict):
        return
    if payload.get("previous_response_id") or payload.get("conversation"):
        _warned_stateful = True
        logger.warning(
            "redactllm: this request continues a stored conversation (previous_response_id / conversation), but "
            "each request gets a fresh placeholder vault, so values masked in earlier requests won't be restored. "
            "Wrap the conversation in `with redactllm.session(vault):`, one vault per user or conversation."
        )


def _rebuild_request(mod: Any, request: Any, body: bytes) -> Any:
    headers = [(k, v) for k, v in request.headers.raw if k.lower() != b"content-length"]
    return mod.Request(request.method, request.url, headers=headers, content=body, extensions=request.extensions)


def _headers_without_hop(response: Any) -> list:
    return [(k, v) for k, v in response.headers.raw if k.lower() not in _HOP_HEADERS]


def _restore_body(content: bytes, vault: Vault) -> bytes:
    obj = json.loads(content)
    return json.dumps(restore_json(obj, vault), ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _module_classes(modname: str) -> Any:
    """Build transport/stream classes for ``httpx`` or ``httpx2`` (same API, different types)."""
    if modname in _classes:
        return _classes[modname]
    mod = importlib.import_module(modname)

    class SyncStream(mod.SyncByteStream):
        def __init__(self, response: Any, proc: SSEProcessor):
            self._response, self._proc = response, proc

        def __iter__(self):
            for chunk in self._response.iter_bytes():
                out = self._proc.feed(chunk)
                if out:
                    yield out
            tail = self._proc.finish()
            if tail:
                yield tail

        def close(self) -> None:
            self._response.close()

    class AsyncStream(mod.AsyncByteStream):
        def __init__(self, response: Any, proc: SSEProcessor):
            self._response, self._proc = response, proc

        async def __aiter__(self):
            async for chunk in self._response.aiter_bytes():
                out = self._proc.feed(chunk)
                if out:
                    yield out
            tail = self._proc.finish()
            if tail:
                yield tail

        async def aclose(self) -> None:
            await self._response.aclose()

    def _restore_response(request: Any, response: Any, ctx: tuple, content: Optional[bytes]) -> Any:
        _, vault = ctx
        try:
            new = _restore_body(content or b"", vault)
        except Exception:
            logger.exception("redactllm: could not restore response; returning it unchanged")
            return None
        return mod.Response(
            response.status_code,
            headers=_headers_without_hop(response),
            content=new,
            request=request,
            extensions=response.extensions,
        )

    class RedactingTransport(mod.BaseTransport):
        def __init__(self, inner: Any, redactor: Optional[Redactor] = None):
            self.inner, self.redactor = inner, redactor

        def handle_request(self, request: Any) -> Any:
            body = request.read() if request.method.upper() == "POST" else b""
            new_body, ctx, err = _prepare(self.redactor, request, body)
            if err is not None:
                if get_config().on_error == "block":
                    return _blocked_response(mod, request, err)
                logger.warning("redactllm: sending UNREDACTED request (on_error='passthrough')")
            if new_body is not None:
                request = _rebuild_request(mod, request, new_body)
            response = self.inner.handle_request(request)
            if ctx is None:
                return response
            ctype = response.headers.get("content-type", "")
            if "text/event-stream" in ctype:
                return mod.Response(
                    response.status_code,
                    headers=_headers_without_hop(response),
                    stream=SyncStream(response, SSEProcessor(ctx[0], ctx[1])),
                    request=request,
                    extensions=response.extensions,
                )
            if "json" in ctype:
                content = response.read()
                restored = _restore_response(request, response, ctx, content)
                response.close()
                return (
                    restored
                    if restored is not None
                    else mod.Response(
                        response.status_code,
                        headers=_headers_without_hop(response),
                        content=content,
                        request=request,
                        extensions=response.extensions,
                    )
                )
            return response

        def close(self) -> None:
            self.inner.close()

    class AsyncRedactingTransport(mod.AsyncBaseTransport):
        def __init__(self, inner: Any, redactor: Optional[Redactor] = None):
            self.inner, self.redactor = inner, redactor

        async def handle_async_request(self, request: Any) -> Any:
            body = await request.aread() if request.method.upper() == "POST" else b""
            new_body, ctx, err = _prepare(self.redactor, request, body)
            if err is not None:
                if get_config().on_error == "block":
                    return _blocked_response(mod, request, err)
                logger.warning("redactllm: sending UNREDACTED request (on_error='passthrough')")
            if new_body is not None:
                request = _rebuild_request(mod, request, new_body)
            response = await self.inner.handle_async_request(request)
            if ctx is None:
                return response
            ctype = response.headers.get("content-type", "")
            if "text/event-stream" in ctype:
                return mod.Response(
                    response.status_code,
                    headers=_headers_without_hop(response),
                    stream=AsyncStream(response, SSEProcessor(ctx[0], ctx[1])),
                    request=request,
                    extensions=response.extensions,
                )
            if "json" in ctype:
                content = await response.aread()
                restored = _restore_response(request, response, ctx, content)
                await response.aclose()
                return (
                    restored
                    if restored is not None
                    else mod.Response(
                        response.status_code,
                        headers=_headers_without_hop(response),
                        content=content,
                        request=request,
                        extensions=response.extensions,
                    )
                )
            return response

        async def aclose(self) -> None:
            await self.inner.aclose()

    ns = type("Classes", (), {"mod": mod, "Sync": RedactingTransport, "Async": AsyncRedactingTransport})
    _classes[modname] = ns
    return ns


# =========================================================================== public helpers


def _http_module_of(http_client: Any) -> Optional[str]:
    for klass in type(http_client).__mro__:
        root = klass.__module__.split(".")[0]
        if root in ("httpx", "httpx2") and klass.__name__ in ("Client", "AsyncClient"):
            return root
    return None


def wrap(client: Any, redactor: Optional[Redactor] = None) -> Any:
    """Protect an existing client in place and return it.

    Accepts an SDK client (``OpenAI()``, ``AsyncOpenAI()``, ``Anthropic()``, ``AsyncAnthropic()``,
    or any SDK keeping its HTTP client on ``._client``) or an ``httpx``/``httpx2`` client.
    """
    http = client
    if _http_module_of(http) is None:
        http = getattr(client, "_client", None)
    modname = _http_module_of(http) if http is not None else None
    if modname is None:
        raise TypeError(
            f"redactllm.wrap() does not know how to protect {type(client).__name__}. "
            "Pass an OpenAI/Anthropic client or an httpx/httpx2 client."
        )
    if not enabled():
        return client  # REDACTLLM_ENABLED=false: leave the client untouched
    ns = _module_classes(modname)
    is_async = isinstance(http, ns.mod.AsyncClient)
    T = ns.Async if is_async else ns.Sync
    if not isinstance(http._transport, T):
        http._transport = T(http._transport, redactor)
    mounts = getattr(http, "_mounts", {})
    for pattern, transport in list(mounts.items()):
        if transport is not None and not isinstance(transport, T):
            mounts[pattern] = T(transport, redactor)
    return client


def unwrap(client: Any) -> Any:
    """Remove redactllm from a client wrapped with :func:`wrap`."""
    http = client if _http_module_of(client) else getattr(client, "_client", client)
    for attr in ("_transport",):
        t = getattr(http, attr, None)
        if t is not None and hasattr(t, "inner") and type(t).__name__.endswith("RedactingTransport"):
            setattr(http, attr, t.inner)
    mounts = getattr(http, "_mounts", {})
    for pattern, t in list(mounts.items()):
        if t is not None and type(t).__name__.endswith("RedactingTransport"):
            mounts[pattern] = t.inner
    return client


def _pick_module(flavor: Optional[str]) -> str:
    if flavor:
        return flavor
    try:
        importlib.import_module("httpx2")
        return "httpx2"
    except ImportError:
        return "httpx"


def http_client(*, flavor: Optional[str] = None, redactor: Optional[Redactor] = None, **kwargs: Any) -> Any:
    """A protected ``httpx2.Client`` (or ``httpx.Client``) for ``OpenAI(http_client=...)``.

    Current OpenAI/Anthropic SDKs use ``httpx2``; pass ``flavor="httpx"`` for older SDKs.
    Extra keyword arguments go to the client constructor (timeouts, proxies...).
    """
    mod = importlib.import_module(_pick_module(flavor))
    return wrap(mod.Client(**kwargs), redactor)


def async_http_client(*, flavor: Optional[str] = None, redactor: Optional[Redactor] = None, **kwargs: Any) -> Any:
    """Async version of :func:`http_client` for ``AsyncOpenAI`` / ``AsyncAnthropic``."""
    mod = importlib.import_module(_pick_module(flavor))
    return wrap(mod.AsyncClient(**kwargs), redactor)


# =========================================================================== install()

_SDK_CLASSES = {
    "openai": ("OpenAI", "AsyncOpenAI"),
    "anthropic": ("Anthropic", "AsyncAnthropic"),
}
_originals: Dict[tuple, Any] = {}


def install(*, redactor: Optional[Redactor] = None, sdks: Optional[tuple] = None) -> list:
    """Protect every OpenAI / Anthropic client created from now on (sync and async, including
    Azure OpenAI and clients created inside LangChain or LiteLLM through these SDKs).

    Returns the list of SDKs that were patched. Call :func:`uninstall` to undo.
    With ``REDACTLLM_ENABLED=false`` (environment or ``.env``) nothing is patched and ``[]`` is returned.
    """
    if not enabled():
        logger.info("redactllm: disabled by REDACTLLM_ENABLED; not patching any SDK")
        return []
    patched = []
    for pkg, names in _SDK_CLASSES.items():
        if sdks is not None and pkg not in sdks:
            continue
        try:
            module = importlib.import_module(pkg)
        except ImportError:
            continue
        for name in names:
            cls = getattr(module, name, None)
            if cls is None or (pkg, name) in _originals:
                continue
            original = cls.__init__

            def patched_init(self, *args, __orig=original, **kwargs):
                __orig(self, *args, **kwargs)
                try:
                    wrap(self, redactor)
                except Exception:
                    logger.exception("redactllm: could not protect %s client", type(self).__name__)

            patched_init.__wrapped__ = original  # type: ignore[attr-defined]
            cls.__init__ = patched_init
            _originals[(pkg, name)] = (cls, original)
        if any(key[0] == pkg for key in _originals):
            patched.append(pkg)
    if patched:
        logger.info("redactllm: protecting %s (mode=%s)", ", ".join(patched), effective_mode())
    return patched


def uninstall() -> None:
    """Undo :func:`install`. Clients created while installed stay protected (use :func:`unwrap`)."""
    for (_, _), (cls, original) in list(_originals.items()):
        cls.__init__ = original
    _originals.clear()


def installed() -> bool:
    return bool(_originals)
