import pytest

import redactllm
from redactllm.validators import gstin_check_char, verhoeff_check_digit


def make_aadhaar(prefix: str = "23456789012") -> str:
    return prefix + verhoeff_check_digit(prefix)


def make_gstin(first14: str = "27AAPFU0939F1Z") -> str:
    return first14 + gstin_check_char(first14)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("REDACTLLM_MODE", raising=False)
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
