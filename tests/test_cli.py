from rag import cli


def test_doctor_reports_missing_key_and_empty_index(settings, monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("")
    monkeypatch.setattr(cli, "get_settings", lambda: settings.model_copy(update={"llm_provider": "groq"}))
    assert cli.main(["doctor"]) == 1
    out = capsys.readouterr().out
    assert "RAG_LLM_API_KEY" in out and "Aucun document" in out


def test_traces_and_metrics_commands(components, carla_rh, monkeypatch, capsys):
    monkeypatch.setattr(cli, "get_settings", lambda: components.settings)
    ans = components.pipeline.ask("Quel est le salaire d'un ingénieur confirmé ?", carla_rh)

    assert cli.main(["traces", "--last", "5"]) == 0
    out = capsys.readouterr().out
    assert ans.trace_id[:8] in out and "carla" in out

    assert cli.main(["traces", "--id", ans.trace_id[:8]]) == 0
    assert '"acl_prefilter"' in capsys.readouterr().out

    assert cli.main(["metrics"]) == 0
    assert '"queries": 1' in capsys.readouterr().out
