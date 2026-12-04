"""NeuroRoute dashboard.  Run with:  streamlit run app.py"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from neuroroute.baseline import run_baseline
from neuroroute.config import LEVELS, ROOT
from neuroroute.logger import RequestLog

st.set_page_config(page_title="NeuroRoute", page_icon="🧭", layout="wide")

EXAMPLES = [
    "What is the capital of Japan?",
    "What is the Quillon Cloud API rate limit for the Team plan?",
    "A team of 12 people wants the Quillon Cloud Team plan billed annually. "
    "What is their total yearly cost after the annual discount?",
    "Step by step: what is 17 * 23 + 456 / 8?",
]
LEVEL_LABEL = {
    "simple": "Simple\\nsmall model",
    "moderate": "Moderate\\nRAG + medium model",
    "hard": "Hard\\nlarge model + verifier",
}


@st.cache_resource(show_spinner="Loading models and knowledge base…")
def load():
    from neuroroute.factory import build

    settings, llm, retriever, router = build()
    return settings, llm, retriever, router, RequestLog(settings.log_db)


def route_diagram(path: list[str]) -> str:
    """Graphviz diagram of the pipeline with the route this query took highlighted."""
    on, off = 'style="filled,rounded" fillcolor="#4f7cff" fontcolor="white"', 'style="rounded" color="#9aa0a6" fontcolor="#6b7280"'
    lines = ["digraph { rankdir=LR; node [shape=box fontname=Helvetica]; edge [color=\"#9aa0a6\"];",
             f'input [label="Input" {on}]; estimator [label="Complexity\\nestimator" {on}];',
             f'output [label="Answer" {on}];']
    for lv in LEVELS:
        lines.append(f'{lv} [label="{LEVEL_LABEL[lv]}" {on if lv in path else off}];')
    lines.append('input -> estimator;')
    if path:
        lines.append(f'estimator -> {path[0]} [color="#4f7cff" penwidth=2];')
        for a, b in zip(path, path[1:]):
            lines.append(f'{a} -> {b} [color="#e8710a" penwidth=2 label="low confidence"];')
        lines.append(f'{path[-1]} -> output [color="#4f7cff" penwidth=2 label="done"];')
    lines.append("}")
    return "\n".join(lines)


def show_result(r: dict, title: str) -> None:
    st.subheader(title)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Final level", r["final_level"])
    c2.metric("Confidence", f"{r['confidence']:.2f}" if r.get("confidence") is not None else "n/a")
    c3.metric("Latency", f"{r['latency_ms']:.0f} ms")
    c4.metric("Est. cost", f"${r['cost']:.6f}")
    st.markdown(r["answer"] or "_(no answer)_")
    with st.expander("Details: calls, signals, sources"):
        if r.get("stop_reason"):
            st.write("**Decision:**", r["stop_reason"])
        if r.get("estimation"):
            st.write("**Estimator reasons:**", ", ".join(r["estimation"]["reasons"]))
        if r.get("tool_result"):
            st.code(r["tool_result"], language="text")
        if r.get("signals"):
            st.write("**Confidence signals:**", {k: v for k, v in r["signals"].items() if v not in (None, "")})
        if r.get("sources"):
            st.write("**Sources:**", "; ".join(r["sources"]))
        st.dataframe(pd.DataFrame(r["steps"]), hide_index=True, width="stretch")


st.title("🧭 NeuroRoute")
st.caption("Self-optimizing AI inference: each query gets only as much model, retrieval and verification as it needs.")

try:
    settings, llm, retriever, router, log = load()
except RuntimeError as exc:
    st.error(str(exc))
    st.stop()

with st.sidebar:
    st.header("Models")
    st.write(f"**Small:** `{settings.small.name}`")
    st.write(f"**Medium:** `{settings.medium.name}`")
    st.write(f"**Large:** `{settings.large.name}`")
    st.write(f"Confidence threshold: **{settings.confidence_threshold}**")
    st.write(f"Cost budget per request: **${settings.max_cost_per_request}**")
    st.caption("Knowledge base: fictional 'Quillon Cloud' docs in data/docs/. Costs are estimates.")

ask_tab, eval_tab, history_tab = st.tabs(["Ask", "Evaluation", "History"])

with ask_tab:
    example = st.selectbox("Try an example", ["(type your own)"] + EXAMPLES)
    query = st.text_area("Question", value="" if example == "(type your own)" else example, height=90)
    compare = st.checkbox("Also run the fixed baseline (always large model) for comparison")
    if st.button("Run", type="primary", disabled=not query.strip()):
        with st.spinner("Routing…"):
            result = router.run(query.strip())
        log.add("neuroroute", result)
        st.graphviz_chart(route_diagram(result["path"]))
        if compare:
            with st.spinner("Running baseline…"):
                base = run_baseline(llm, retriever, settings, query.strip())
            log.add("baseline", base)
            left, right = st.columns(2)
            with left:
                show_result(result, "NeuroRoute")
            with right:
                show_result(base, "Baseline")
        else:
            show_result(result, "NeuroRoute")

with eval_tab:
    summaries = sorted((ROOT / "results").glob("summary_*.json"), reverse=True)
    if not summaries:
        st.info("No evaluation yet. Run:  `python -m neuroroute.evaluate --split test`")
    else:
        chosen = st.selectbox("Evaluation run", summaries, format_func=lambda p: p.name)
        s = json.loads(Path(chosen).read_text(encoding="utf-8"))
        nr, bl, comp = s["neuroroute"], s["baseline"], s["comparison"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Accuracy (NeuroRoute vs baseline)", f"{nr['accuracy']:.0%}",
                  f"{comp['accuracy_diff_points']:+.1f} pts vs {bl['accuracy']:.0%}")
        c2.metric("Cost saving", f"{comp.get('cost_saving_pct', 0):.1f}%",
                  f"${nr['total_cost']:.5f} vs ${bl['total_cost']:.5f}", delta_color="off")
        c3.metric("Avg latency", f"{nr['avg_latency_ms']:.0f} ms",
                  f"{comp.get('latency_change_pct', 0):+.1f}% vs baseline", delta_color="inverse")

        table = pd.DataFrame({"NeuroRoute": nr, "Baseline": bl}).drop(
            ["final_level_counts", "start_level_counts"], errors="ignore")
        st.dataframe(table.astype(str), width="stretch")

        left, right = st.columns(2)
        with left:
            st.write("**Where queries finished**")
            st.bar_chart(pd.Series(nr["final_level_counts"], name="queries"))
        with right:
            st.write("**Accuracy by category**")
            cats = pd.DataFrame(s["by_category"]).T[["neuroroute_accuracy", "baseline_accuracy"]]
            st.bar_chart(cats, stack=False)

        csv = chosen.with_name(chosen.name.replace("summary_", "eval_").replace(".json", ".csv"))
        if csv.exists():
            st.write("**Per-question results**")
            st.dataframe(pd.read_csv(csv), hide_index=True, width="stretch")
        st.caption(json.dumps(s.get("meta", {})))

with history_tab:
    rows = log.recent()
    if rows:
        st.dataframe(pd.DataFrame(rows).drop(columns=["steps"]), hide_index=True, width="stretch")
    else:
        st.info("No requests logged yet.")
