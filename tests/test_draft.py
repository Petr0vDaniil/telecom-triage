"""Маршрут, отказ и шаблонный черновик."""
from src import draft as D

ART = {"id": "KB-001", "title": "Fix signal", "sub_intent": "no_signal_or_calls", "steps": ["Restart the phone.", "Check coverage."],
       "escalate_if": "No signal after restart."}


def cls(sub="no_signal_or_calls", prob=0.8, top=None):
    return {"sub_intent": sub, "prob": prob, "top": top or [(sub, prob), ("mobile_data_hotspot", 0.1), ("roaming_charges", 0.05)]}


def test_route_queue_priority_and_security_rule():
    assert D.route("network_issue", "no_signal_or_calls", "medium") == {"queue": "tech_network", "priority": "P2", "rule": None}
    r = D.route("account_security", "sim_number_lost_stolen", "high")
    assert r["queue"] == "security" and r["priority"] == "P1" and r["rule"] == "security_high"
    assert D.route("account_security", "sim_number_lost_stolen", "low")["queue"] == "account_support"


def test_refusal_reasons():
    assert D.refusal_reasons(cls(), ART, 0.6) == []
    assert "other" in D.refusal_reasons(cls("other"), ART, 0.6)
    assert "low_prob" in D.refusal_reasons(cls(prob=0.1, top=[("no_signal_or_calls", 0.1)]), ART, 0.6)
    assert D.refusal_reasons(cls(), None, float("nan"))[-1] == "no_article"
    assert "low_score" in D.refusal_reasons(cls(), ART, 0.1)
    off = {**ART, "sub_intent": "billing_dispute"}
    assert "not_in_topk" in D.refusal_reasons(cls(), off, 0.6)


def test_template_is_verbatim_and_refusal_names_queue():
    rt = D.route("network_issue", "no_signal_or_calls", "high")
    t = D.template(ART, rt)
    for s in ART["steps"]:
        assert f"{s} [KB-001]" in t
    assert "No signal after restart. → tech_network" in t
    assert D.refusal(rt) == "Подтверждённой инструкции нет. Эскалировать в tech_network."


def test_no_substance_rule():
    from src.classify import no_substance
    assert no_substance("Hello, thank you for calling Union Mobile. my name is [NAME], how can I assist you today?")
    assert no_substance("")
    assert not no_substance("Hello [NAME], I'm calling to cancel my mobile service.")
    assert not no_substance("Hello, thank you for calling Union Mobile. my name is [NAME], and my Cloud DVR package fails.")
