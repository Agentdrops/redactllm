import pytest

import redactllm
from redactllm.detection.validators import gstin_check_char, verhoeff_check_digit


def make_aadhaar(prefix: str = "23456789012") -> str:
    return prefix + verhoeff_check_digit(prefix)


def make_gstin(first14: str = "27AAPFU0939F1Z") -> str:
    return first14 + gstin_check_char(first14)


@pytest.fixture(autouse=True)
def _clean(monkeypatch, tmp_path, request):
    # Most tests compare exact text such as "<PHONE_1>", so their vaults issue untagged
    # placeholders. Tests marked @pytest.mark.tagged get real random tags ("<PHONE_1·k3f9>").
    if request.node.get_closest_marker("tagged") is None:
        monkeypatch.setattr("redactllm.core.vault.new_tag", lambda n=4: "")
    monkeypatch.delenv("REDACTLLM_MODE", raising=False)
    monkeypatch.delenv("REDACTLLM_ENABLED", raising=False)
    monkeypatch.chdir(tmp_path)  # never pick up a developer's real .env
    redactllm.reset()
    yield
    redactllm.uninstall()
    redactllm.reset()


@pytest.fixture
def aadhaar():
    return make_aadhaar()


@pytest.fixture
def gstin():
    return make_gstin()
