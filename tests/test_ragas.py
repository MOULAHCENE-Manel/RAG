import pytest

from rag.config import Settings
from rag.evaluation.ragas_eval import build_samples, judge_config
from rag.evaluation.runner import EvalCase


def test_judge_defaults_to_ollama_in_extractive_mode():
    cfg = judge_config(Settings(llm_provider="extractive", _env_file=None))
    assert cfg["provider"] == "ollama" and cfg["model"] == "qwen2.5:7b"
    cfg = judge_config(Settings(llm_provider="groq", llm_model="llama-3.1-8b-instant", llm_api_key="k",
                                _env_file=None))
    assert cfg == {"provider": "groq", "model": "llama-3.1-8b-instant", "base_url": None, "api_key": "k"}


def test_ragas_samples_exclude_abstentions():
    cases = [EvalCase("a", "q1", "u", reference_answer="r1"), EvalCase("b", "q2", "u", must_abstain=True),
             EvalCase("c", "q3", "u")]
    report = {"cases": [
        {"id": "a", "question": "q1", "answer": "rep [1]", "abstained": False, "contexts": ["ctx"]},
        {"id": "b", "question": "q2", "answer": "Je ne sais pas", "abstained": True, "contexts": []},
        {"id": "c", "question": "q3", "answer": "rep", "abstained": False, "contexts": ["ctx"]},
    ]}
    samples = build_samples(report, cases)
    assert samples == [
        {"user_input": "q1", "response": "rep [1]", "retrieved_contexts": ["ctx"], "reference": "r1"},
        {"user_input": "q3", "response": "rep", "retrieved_contexts": ["ctx"]},
    ]


def test_ragas_judge_with_gemini_builds():
    pytest.importorskip("ragas")
    from rag.evaluation.ragas_eval import build_judge_llm

    s = Settings(llm_provider="gemini", llm_model="gemini-2.5-flash", llm_api_key="k",
                 llm_reasoning_effort="none", _env_file=None)
    wrapper, cfg = build_judge_llm(s)
    assert cfg["provider"] == "gemini"
    assert "generativelanguage.googleapis.com" in str(wrapper.langchain_llm.openai_api_base)
    assert wrapper.langchain_llm.reasoning_effort == "none"
