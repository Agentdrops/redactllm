import io
import json

import pytest

from redactllm.cli import main


def test_cli_text(monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", io.StringIO("call 98450 12345, mail ravi@example.com"))
    assert main([]) == 0
    out = capsys.readouterr()
    assert out.out.strip() == "call <PHONE_1>, mail <EMAIL_1>"
    assert "redacted 2 item(s)" in out.err


def test_cli_json_and_policy(tmp_path, capsys):
    f = tmp_path / "note.txt"
    f.write_text("mail ravi@example.com from 203.0.113.9")
    assert main([str(f), "--json", "--policy", "IP_ADDRESS=allow"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["text"] == "mail <EMAIL_1> from 203.0.113.9"
    assert [e["action"] for e in data["entities"]] == ["mask", "allow"]


def test_cli_bad_policy_is_a_usage_error(capsys):
    for bad in (["--policy", "EMAIL"], ["--policy", "EMAIL=nope"]):
        with pytest.raises(SystemExit) as exc:
            main(bad)
        assert exc.value.code == 2
    assert "Traceback" not in capsys.readouterr().err


def test_cli_missing_file(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        main([str(tmp_path / "missing.txt")])
    assert exc.value.code == 2
    assert "cannot read" in capsys.readouterr().err
