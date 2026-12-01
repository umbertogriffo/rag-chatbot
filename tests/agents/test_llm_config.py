from services.agent_service import nodes


def test_defaults_to_local_llama(monkeypatch):
    for k in ("AGENT_LLM_BASE_URL", "AGENT_LLM_API_KEY", "AGENT_LLM_MODEL"):
        monkeypatch.setattr(nodes.settings, k, "")
    llm = nodes._llm()
    assert llm.openai_api_base.endswith("/v1") and "8080" in llm.openai_api_base
    assert llm.model_name == nodes.settings.MODEL


def test_hosted_endpoint_overrides_local(monkeypatch):
    monkeypatch.setattr(nodes.settings, "AGENT_LLM_BASE_URL", "https://api.groq.com/openai/v1")
    monkeypatch.setattr(nodes.settings, "AGENT_LLM_API_KEY", "k")
    monkeypatch.setattr(nodes.settings, "AGENT_LLM_MODEL", "some-model")
    llm = nodes._llm()
    assert llm.openai_api_base == "https://api.groq.com/openai/v1"
    assert llm.model_name == "some-model"
    assert llm.max_retries == 4
