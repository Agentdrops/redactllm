import io
import json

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
