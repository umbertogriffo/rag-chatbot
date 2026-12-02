from langraph import tools


def test_read_file_numbers_lines(tmp_path, monkeypatch):
    (tmp_path / "a.py").write_text("x = 1\n\ny = 2\n")
    monkeypatch.setattr(tools.settings, "AGENT_WORKSPACE", tmp_path)
    out = tools.read_file.invoke({"path": "a.py"})
    assert out.splitlines() == ["1| x = 1", "2| ", "3| y = 2"]


def test_read_file_still_blocks_secrets(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("SECRET=1")
    monkeypatch.setattr(tools.settings, "AGENT_WORKSPACE", tmp_path)
    assert tools.read_file.invoke({"path": ".env"}).startswith("Error")
