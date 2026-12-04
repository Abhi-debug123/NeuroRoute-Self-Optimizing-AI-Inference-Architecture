"""The NeuroRoute LangGraph pipeline.

Input -> Complexity Estimator -> simple | moderate | hard -> Confidence Check
      -> confident: finish, otherwise escalate one level (until hard or out of budget)
"""
from __future__ import annotations

import operator
import time
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from .config import LEVELS, ModelSpec, Settings
from .confidence import combine, hedge_score, parse_verifier, retrieval_signal, split_confidence
from .estimator import estimate
from .llm import LLMClient, LLMResult
from .prompts import (
    ANSWER_SYSTEM, HARD_SYSTEM, VERIFY_SYSTEM, build_answer_prompt, build_verify_prompt,
)
from .tools import calculate_in_text


class RouteState(TypedDict, total=False):
    query: str
    estimation: dict
    level: str  # level currently being tried
    retrieval_probe: float | None
    tool_result: str | None
    context: list[dict]
    answer: str
    confidence: float
    signals: dict
    decision: str  # next level, or "end"
    stop_reason: str
    path: Annotated[list[str], operator.add]  # levels tried, in order
    steps: Annotated[list[dict], operator.add]  # every model / tool call with its cost


def _step(node: str, role: str, model: str, latency_ms: float, cost: float = 0.0,
          input_tokens: int = 0, output_tokens: int = 0) -> dict:
    return {"node": node, "role": role, "model": model, "input_tokens": input_tokens,
            "output_tokens": output_tokens, "latency_ms": round(latency_ms, 1), "cost": cost}


def _llm_step(node: str, role: str, r: LLMResult) -> dict:
    return _step(node, role, r.model, r.latency_ms, r.cost, r.input_tokens, r.output_tokens)


class NeuroRouter:
    def __init__(self, llm: LLMClient, retriever, settings: Settings):
        self.llm = llm
        self.retriever = retriever
        self.s = settings
        self.app = self._build()

    # ---------- helpers ----------
    def _about_docs(self, state: RouteState, loose: bool = False) -> bool:
        probe = state.get("retrieval_probe")
        threshold = self.s.retrieval_threshold * (0.85 if loose else 1.0)
        return probe is not None and probe >= threshold

    def _retrieve(self, node: str, query: str, k: int) -> tuple[list[dict], list[dict]]:
        if self.retriever is None:
            return [], []
        start = time.perf_counter()
        hits = self.retriever.search(query, k)
        return hits, [_step(node, "retrieve", "chromadb", (time.perf_counter() - start) * 1000)]

    def _answer(self, node: str, spec: ModelSpec, state: RouteState, context: list[dict],
                hard: bool = False, feedback: str | None = None) -> tuple[str, float | None, dict]:
        messages = [
            {"role": "system", "content": HARD_SYSTEM if hard else ANSWER_SYSTEM},
            {"role": "user", "content": build_answer_prompt(
                state["query"], context, state.get("tool_result"), feedback)},
        ]
        result = self.llm.chat(spec, messages, self.s.max_tokens)
        answer, self_conf = split_confidence(result.text)
        return answer, self_conf, _llm_step(node, "answer", result)

    def _verify(self, node: str, query: str, context: list[dict], answer: str) -> tuple[float | None, str, dict]:
        spec = self.s.verifier_for(node)
        messages = [
            {"role": "system", "content": VERIFY_SYSTEM},
            {"role": "user", "content": build_verify_prompt(query, context, answer)},
        ]
        result = self.llm.chat(spec, messages, 150)
        score, issue = parse_verifier(result.text)
        return score, issue, _llm_step(node, "verify", result)

    def _finish_level(self, node: str, state: RouteState, answer: str, self_conf: float | None,
                      verifier: float | None, issue: str, context: list[dict], steps: list[dict]) -> dict:
        signals = {
            "verifier": verifier,
            "self": self_conf,
            "hedge": hedge_score(answer),
            "retrieval": retrieval_signal(context[0]["score"]) if context and self._about_docs(state) else None,
        }
        return {
            "answer": answer,
            "context": context,
            "signals": {**signals, "issue": issue},
            "confidence": combine(signals),
            "path": [node],
            "steps": steps,
        }

    # ---------- nodes ----------
    def estimator_node(self, state: RouteState) -> dict:
        start = time.perf_counter()
        probe = None
        if self.retriever is not None:
            hits = self.retriever.search(state["query"], k=1)
            probe = hits[0]["score"] if hits else 0.0
        est = estimate(state["query"], probe, self.s.retrieval_threshold)
        steps = [_step("estimator", "route", "rules + local embeddings", (time.perf_counter() - start) * 1000)]

        t = time.perf_counter()
        tool_result = calculate_in_text(state["query"])
        if tool_result:
            steps.append(_step("estimator", "tool", "calculator", (time.perf_counter() - t) * 1000))
        return {"estimation": est.as_dict(), "level": est.level, "retrieval_probe": probe,
                "tool_result": tool_result, "steps": steps}

    def simple_node(self, state: RouteState) -> dict:
        answer, self_conf, step = self._answer("simple", self.s.small, state, [])
        verifier, issue, vstep = self._verify("simple", state["query"], [], answer)
        return self._finish_level("simple", state, answer, self_conf, verifier, issue, [], [step, vstep])

    def moderate_node(self, state: RouteState) -> dict:
        context, steps = self._retrieve("moderate", state["query"], 3) if self._about_docs(state, loose=True) else ([], [])
        answer, self_conf, step = self._answer("moderate", self.s.medium, state, context)
        verifier, issue, vstep = self._verify("moderate", state["query"], context, answer)
        return self._finish_level("moderate", state, answer, self_conf, verifier, issue, context,
                                  steps + [step, vstep])

    def hard_node(self, state: RouteState) -> dict:
        context, steps = self._retrieve("hard", state["query"], 5) if self._about_docs(state, loose=True) else ([], [])
        answer, self_conf, step = self._answer("hard", self.s.large, state, context, hard=True)
        steps.append(step)
        verifier, issue, vstep = self._verify("hard", state["query"], context, answer)
        steps.append(vstep)

        spent = sum(s["cost"] for s in state.get("steps", [])) + sum(s["cost"] for s in steps)
        if verifier is not None and verifier < self.s.confidence_threshold and spent < self.s.max_cost_per_request:
            # One revision round: the large model fixes the problem the verifier found.
            answer, self_conf, step = self._answer("hard", self.s.large, state, context, hard=True,
                                                   feedback=issue or "the answer may be incorrect")
            verifier, issue, vstep = self._verify("hard", state["query"], context, answer)
            step["role"], vstep["role"] = "revise", "re-verify"
            steps += [step, vstep]
        return self._finish_level("hard", state, answer, self_conf, verifier, issue, context, steps)

    def check_node(self, state: RouteState) -> dict:
        conf, level = state["confidence"], state["level"]
        threshold = self.s.confidence_threshold
        spent = sum(s["cost"] for s in state["steps"])
        if conf >= threshold:
            return {"decision": "end", "stop_reason": f"confident ({conf:.2f} ≥ {threshold})"}
        if level == LEVELS[-1]:
            return {"decision": "end", "stop_reason": f"low confidence ({conf:.2f}) but already at the highest level"}
        if spent >= self.s.max_cost_per_request:
            return {"decision": "end", "stop_reason": f"cost budget reached (${spent:.5f})"}
        nxt = LEVELS[LEVELS.index(level) + 1]
        return {"decision": nxt, "level": nxt,
                "stop_reason": f"low confidence ({conf:.2f} < {threshold}), escalated to {nxt}"}

    # ---------- graph ----------
    def _build(self):
        g = StateGraph(RouteState)
        g.add_node("estimator", self.estimator_node)
        g.add_node("simple", self.simple_node)
        g.add_node("moderate", self.moderate_node)
        g.add_node("hard", self.hard_node)
        g.add_node("check", self.check_node)

        g.add_edge(START, "estimator")
        g.add_conditional_edges("estimator", lambda s: s["level"], list(LEVELS))
        for level in LEVELS:
            g.add_edge(level, "check")
        g.add_conditional_edges("check", lambda s: END if s["decision"] == "end" else s["decision"],
                                [*LEVELS, END])
        return g.compile()

    def run(self, query: str) -> dict:
        start = time.perf_counter()
        final = self.app.invoke({"query": query, "path": [], "steps": []})
        return summarize(final, (time.perf_counter() - start) * 1000)


def summarize(state: dict, wall_ms: float) -> dict:
    steps = state.get("steps", [])
    path = state.get("path", [])
    return {
        "query": state["query"],
        "answer": state.get("answer", ""),
        "path": path,
        "final_level": path[-1] if path else "",
        "escalations": max(len(path) - 1, 0),
        "confidence": state.get("confidence"),
        "signals": state.get("signals", {}),
        "estimation": state.get("estimation", {}),
        "tool_result": state.get("tool_result"),
        "sources": [c["source"] for c in state.get("context", [])],
        "stop_reason": state.get("stop_reason", ""),
        "steps": steps,
        "llm_calls": sum(1 for s in steps if s["input_tokens"] or s["output_tokens"]),
        "input_tokens": sum(s["input_tokens"] for s in steps),
        "output_tokens": sum(s["output_tokens"] for s in steps),
        "cost": sum(s["cost"] for s in steps),
        "latency_ms": round(wall_ms, 1),
    }
