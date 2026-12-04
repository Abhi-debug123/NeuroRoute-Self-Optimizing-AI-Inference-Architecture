"""Offline tests: a fake LLM and fake retriever, so no API key or network is needed."""
from __future__ import annotations

import pytest

from neuroroute.baseline import run_baseline
from neuroroute.config import ModelSpec, Settings
from neuroroute.confidence import combine, hedge_score, parse_verifier, split_confidence
from neuroroute.estimator import estimate
from neuroroute.evaluate import build_summary, is_correct, keyword_hit
from neuroroute.llm import LLMResult
from neuroroute.router import NeuroRouter
from neuroroute.tools import calculate_in_text

SMALL = ModelSpec("small", 0.05, 0.08)
MEDIUM = ModelSpec("medium", 0.1, 0.3)
LARGE = ModelSpec("large", 0.6, 0.8)
SETTINGS = Settings(small=SMALL, medium=MEDIUM, large=LARGE)


class FakeLLM:
    """Answers come from a per-model script; verifier calls return a per-model score."""

    def __init__(self, answers: dict[str, str], verifier_scores: dict[str, float]):
        self.answers = answers
        self.scores = verifier_scores
        self.calls: list[tuple[str, str]] = []

    def chat(self, spec, messages, max_tokens=512):
        verifying = "review answers" in messages[0]["content"]
        self.calls.append((spec.name, "verify" if verifying else "answer"))
        if verifying:
            text = f'{{"score": {self.scores[spec.name]}, "issue": ""}}'
        else:
            text = self.answers[spec.name]
        return LLMResult(text, spec.name, 100, 20, 5.0, spec.cost(100, 20))


class FakeRetriever:
    def __init__(self, score: float):
        self.score = score

    def search(self, query, k=3):
        return [{"text": "Team plan costs $29 per seat per month.", "source": "plans.md › Team plan",
                 "score": self.score}][:k]


# ---------- estimator ----------
def test_short_question_is_simple():
    assert estimate("What is the capital of Japan?").level == "simple"


def test_document_question_is_moderate():
    est = estimate("What is the Team plan price?", retrieval_score=0.6, retrieval_threshold=0.4)
    assert est.level == "moderate" and est.needs_retrieval


def test_comparison_with_numbers_is_hard():
    est = estimate("Compare the Team and Enterprise plans for 25 employees and calculate the total per year.")
    assert est.level == "hard"


# ---------- tools ----------
def test_calculator_finds_expressions():
    assert calculate_in_text("Step by step: what is 17 * 23 + 456 / 8?") == "17 * 23 + 456 / 8 = 448"


def test_calculator_ignores_plain_numbers_and_rejects_unsafe_input():
    assert calculate_in_text("Uptime was 99.5% last month") is None
    assert calculate_in_text("__import__('os')") is None


# ---------- confidence ----------
def test_split_confidence_variants():
    assert split_confidence("Tokyo.\nCONFIDENCE: 0.9") == ("Tokyo.", 0.9)
    assert split_confidence("Tokyo.\n**Confidence:** 85%")[1] == pytest.approx(0.85)
    assert split_confidence("Tokyo.") == ("Tokyo.", None)


def test_parse_verifier():
    assert parse_verifier('```json\n{"score": 0.4, "issue": "wrong total"}\n```') == (0.4, "wrong total")
    assert parse_verifier("score 0.8")[0] == 0.8


def test_hedging_caps_confidence():
    assert hedge_score("I don't know the answer.") == 0.2
    assert combine({"verifier": 1.0, "self": 1.0, "hedge": 0.2}) <= 0.5
    assert combine({"verifier": 0.9, "self": None, "hedge": 1.0}) > 0.9


# ---------- routing ----------
def test_confident_simple_query_stops_at_simple():
    llm = FakeLLM({"small": "Tokyo.\nCONFIDENCE: 0.95"}, {"small": 0.95})
    r = NeuroRouter(llm, None, SETTINGS).run("What is the capital of Japan?")
    assert r["path"] == ["simple"]
    assert r["answer"] == "Tokyo."
    assert r["escalations"] == 0
    assert llm.calls == [("small", "answer"), ("small", "verify")]


def test_low_confidence_escalates_to_hard_and_revises():
    llm = FakeLLM(
        {"small": "Not sure.\nCONFIDENCE: 0.3", "medium": "Maybe 10.\nCONFIDENCE: 0.5", "large": "42.\nCONFIDENCE: 0.6"},
        {"small": 0.1, "medium": 0.2},
    )
    r = NeuroRouter(llm, None, SETTINGS).run("What is the answer?")
    assert r["path"] == ["simple", "moderate", "hard"]
    assert r["escalations"] == 2
    roles = [s["role"] for s in r["steps"] if s["node"] == "hard"]
    assert roles == ["answer", "verify", "revise", "re-verify"]  # low verifier score -> one revision
    assert "highest level" in r["stop_reason"]


def test_document_query_uses_retrieval_and_sources():
    llm = FakeLLM({"medium": "$29 per seat per month.\nCONFIDENCE: 0.9"}, {"medium": 0.9})
    r = NeuroRouter(llm, FakeRetriever(0.7), SETTINGS).run("What is the Team plan price?")
    assert r["path"] == ["moderate"]
    assert r["sources"] == ["plans.md › Team plan"]
    assert r["signals"]["retrieval"] == 1.0


def test_cost_budget_stops_escalation():
    tight = Settings(small=SMALL, medium=MEDIUM, large=LARGE, max_cost_per_request=1e-9)
    llm = FakeLLM({"small": "Unsure.\nCONFIDENCE: 0.2"}, {"small": 0.1})
    r = NeuroRouter(llm, None, tight).run("What is the capital of Japan?")
    assert r["path"] == ["simple"]
    assert "budget" in r["stop_reason"]


def test_baseline_always_uses_large_model():
    llm = FakeLLM({"large": "$29.\nCONFIDENCE: 0.9"}, {})
    r = run_baseline(llm, FakeRetriever(0.7), SETTINGS, "What is the Team plan price?")
    assert llm.calls == [("large", "answer")]
    assert r["answer"] == "$29." and r["llm_calls"] == 1


# ---------- grading ----------
def test_keyword_matching():
    assert keyword_hit("The total is $3,549.60 per year.", "3549.6|3549.60")
    assert keyword_hit("It uses AES-256.", "aes-256|aes 256")
    assert not keyword_hit("1800 bits", "8")
    assert not keyword_hit("It costs 290 dollars", "29")
    assert is_correct("Mumbai and Singapore", ["mumbai", "singapore"])
    assert not is_correct("Mumbai only", ["mumbai", "singapore"])


def test_summary_math():
    rows = [
        {"category": "general", "nr_correct": True, "bl_correct": True, "nr_cost": 0.001, "bl_cost": 0.004,
         "nr_latency_ms": 100.0, "bl_latency_ms": 400.0, "nr_llm_calls": 2, "bl_llm_calls": 1,
         "nr_escalations": 0, "nr_final_level": "simple", "nr_start_level": "simple", "nr_error": "", "bl_error": ""},
        {"category": "docs", "nr_correct": False, "bl_correct": True, "nr_cost": 0.003, "bl_cost": 0.004,
         "nr_latency_ms": 300.0, "bl_latency_ms": 400.0, "nr_llm_calls": 4, "bl_llm_calls": 1,
         "nr_escalations": 1, "nr_final_level": "moderate", "nr_start_level": "simple", "nr_error": "", "bl_error": ""},
    ]
    s = build_summary(rows)
    assert s["neuroroute"]["accuracy"] == 0.5 and s["baseline"]["accuracy"] == 1.0
    assert s["comparison"]["cost_saving_pct"] == 50.0
    assert s["comparison"]["accuracy_diff_points"] == -50.0
    assert s["neuroroute"]["escalation_rate"] == 0.5
