"""Сквозной analyze(): схема ответа, вход из реплик диалога, латентность < 2 с на CPU (после загрузки моделей)."""
import pytest

from src import CFG, ROOT
from src.pipeline import inputs_from_turns

TURNS = [
    {"speaker": "agent", "text": "Thank you for calling Union Mobile, this is Ray. How can I help?"},
    {"speaker": "client", "text": "Hi, my phone has no signal since yesterday and I can't make calls."},
    {"speaker": "agent", "text": "Sorry to hear that. Can you confirm your PIN?"},
    {"speaker": "client", "text": "Sure, it's 1234."},
    {"speaker": "client", "text": "It happens at home and at work."},
    {"speaker": "agent", "text": "Have you tried restarting your phone?"},
    {"speaker": "client", "text": "Yes, it did not help."},
]
KEYS = {"input", "intent", "sub_intent", "sub_intent_top3", "urgency", "sentiment", "entities", "queue", "priority",
        "route_rule", "articles", "chosen_article", "refused", "refusal_reasons", "draft", "latency_ms"}


def test_inputs_from_turns_stop_at_agent_action():
    x = inputs_from_turns(TURNS)
    assert x["request_pre_agent"].startswith("Hi, my phone has no signal")
    assert "at home and at work" in x["request_pre_agent"]
    assert "did not help" not in x["request_pre_agent"]          # после «Have you tried…» — действие агента
    assert "did not help" in x["client_all"] and "[REDACTED]" in x["client_all"]   # PIN замаскирован


needs_models = pytest.mark.skipif(not (ROOT / CFG["models_dir"] / "sub_intent.joblib").exists(), reason="нет моделей: make train")


@needs_models
def test_analyze_schema_and_latency():
    from src.pipeline import analyze

    analyze("warm-up")
    for x in ("My phone has no signal since yesterday and I cannot make calls at home.", TURNS):
        r = analyze(x)
        assert KEYS <= set(r)
        assert len(r["sub_intent_top3"]) == 3 and r["queue"] and r["priority"] in {"P1", "P2", "P3"}
        assert r["refused"] == bool(r["refusal_reasons"])
        assert r["draft"].startswith("Подтверждённой") if r["refused"] else f"[{r['chosen_article']}]" in r["draft"]
        assert all(set(e) == {"type", "text", "start", "end"} for e in r["entities"])
        assert r["latency_ms"]["total"] < 2000, r["latency_ms"]
