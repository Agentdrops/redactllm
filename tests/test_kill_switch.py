"""REDACTLLM_ENABLED=false turns redactllm off completely, from the environment or a .env file."""

import pytest

import redactllm
from redactllm.core import envfile

from .test_transport import FLAVORS, MSG, chat, client_for


def disable_via_dotenv(path, value="false"):
    (path / ".env").write_text(f"OPENAI_API_KEY=sk-test\n# comment\nREDACTLLM_ENABLED={value}\n")
    envfile.clear_cache()


def test_enabled_by_default():
    assert redactllm.enabled() and redactllm.effective_mode() == "redact"


@pytest.mark.parametrize("value", ["false", "False", "0", "no", "off"])
def test_env_var_disables(monkeypatch, value):
    monkeypatch.setenv("REDACTLLM_ENABLED", value)
    assert not redactllm.enabled() and redactllm.effective_mode() == "off"


def test_dotenv_disables(tmp_path):
    disable_via_dotenv(tmp_path)
    assert not redactllm.enabled()
    assert redactllm.redact(MSG).text == MSG
    assert redactllm.detect(MSG) == []


def test_dotenv_found_in_parent_folder(tmp_path, monkeypatch):
    disable_via_dotenv(tmp_path)
    sub = tmp_path / "app" / "src"
    sub.mkdir(parents=True)
    monkeypatch.chdir(sub)
    envfile.clear_cache()
    assert not redactllm.enabled()


def test_real_env_var_beats_dotenv(tmp_path, monkeypatch):
    disable_via_dotenv(tmp_path)
    monkeypatch.setenv("REDACTLLM_ENABLED", "true")
    assert redactllm.enabled()


def test_disabled_beats_configure_and_mode(monkeypatch):
    redactllm.configure(mode="redact")
    monkeypatch.setenv("REDACTLLM_MODE", "redact")
    monkeypatch.setenv("REDACTLLM_ENABLED", "false")
    assert redactllm.effective_mode() == "off"


def test_mode_read_from_dotenv(tmp_path):
    (tmp_path / ".env").write_text('REDACTLLM_MODE="detect"\n')
    envfile.clear_cache()
    assert redactllm.effective_mode() == "detect"


def test_unknown_value_keeps_protection_on(monkeypatch):
    monkeypatch.setenv("REDACTLLM_ENABLED", "maybe")
    assert redactllm.enabled()


def test_install_patches_nothing_when_disabled(tmp_path):
    pytest.importorskip("openai")
    disable_via_dotenv(tmp_path)
    assert redactllm.install() == []
    assert not redactllm.installed()


@pytest.mark.parametrize("flavor", FLAVORS)
def test_wrap_leaves_client_untouched(flavor, tmp_path):
    disable_via_dotenv(tmp_path)
    client, server = client_for(flavor)
    assert "RedactingTransport" not in type(client._transport).__name__
    chat(client)
    assert server.seen[-1][2]["messages"][0]["content"] == MSG


def test_parse_handles_quotes_export_and_comments():
    text = "export REDACTLLM_ENABLED='false'\nREDACTLLM_MODE=detect # dry run\n\n#X=1\nBAD LINE\n"
    assert envfile.parse(text) == {"REDACTLLM_ENABLED": "false", "REDACTLLM_MODE": "detect"}
