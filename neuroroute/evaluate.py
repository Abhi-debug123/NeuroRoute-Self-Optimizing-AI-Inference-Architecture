"""Run the test set through NeuroRoute and the fixed baseline, and compare them.

    python -m neuroroute.evaluate --split test
    python -m neuroroute.evaluate --split dev --limit 5      # quick check
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from datetime import datetime
from pathlib import Path

from .baseline import run_baseline
from .config import ROOT

TESTSET = ROOT / "data" / "testset.jsonl"
RESULTS_DIR = ROOT / "results"


# ---------- grading ----------
def normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)  # 1,450 -> 1450
    return text.replace("$", " ").replace("₹", " ").replace("**", "")


def keyword_hit(text: str, keyword: str) -> bool:
    """keyword may list alternatives separated by '|'. Matches whole tokens only."""
    norm = normalize(text)
    for alt in keyword.split("|"):
        alt = normalize(alt).strip()
        if alt and re.search(r"(?<![\w.])" + re.escape(alt) + r"(?!\w)", norm):
            return True
    return False


def is_correct(answer: str, keywords: list[str]) -> bool:
    return bool(answer) and all(keyword_hit(answer, k) for k in keywords)


# ---------- metrics ----------
def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(0.95 * (len(ordered) - 1)))]


def summarize_system(rows: list[dict], prefix: str) -> dict:
    ok = [r for r in rows if not r.get(f"{prefix}_error")]
    lat = [r[f"{prefix}_latency_ms"] for r in ok]
    cost = [r[f"{prefix}_cost"] for r in ok]
    return {
        "questions": len(rows),
        "errors": len(rows) - len(ok),
        "accuracy": round(sum(r[f"{prefix}_correct"] for r in rows) / len(rows), 3) if rows else 0.0,
        "avg_latency_ms": round(statistics.mean(lat), 1) if lat else 0.0,
        "p95_latency_ms": round(_p95(lat), 1),
        "total_cost": round(sum(cost), 6),
        "avg_cost": round(statistics.mean(cost), 7) if cost else 0.0,
        "avg_llm_calls": round(statistics.mean(r[f"{prefix}_llm_calls"] for r in ok), 2) if ok else 0.0,
    }


def build_summary(rows: list[dict]) -> dict:
    nr, bl = summarize_system(rows, "nr"), summarize_system(rows, "bl")
    ok = [r for r in rows if not r.get("nr_error")]
    nr["escalation_rate"] = round(sum(r["nr_escalations"] > 0 for r in ok) / len(ok), 3) if ok else 0.0
    nr["final_level_counts"] = {lv: sum(r["nr_final_level"] == lv for r in ok) for lv in ("simple", "moderate", "hard")}
    nr["start_level_counts"] = {lv: sum(r["nr_start_level"] == lv for r in ok) for lv in ("simple", "moderate", "hard")}

    by_category = {}
    for cat in sorted({r["category"] for r in rows}):
        sub = [r for r in rows if r["category"] == cat]
        by_category[cat] = {
            "questions": len(sub),
            "neuroroute_accuracy": round(sum(r["nr_correct"] for r in sub) / len(sub), 3),
            "baseline_accuracy": round(sum(r["bl_correct"] for r in sub) / len(sub), 3),
            "neuroroute_avg_cost": round(statistics.mean(r["nr_cost"] for r in sub), 7),
            "baseline_avg_cost": round(statistics.mean(r["bl_cost"] for r in sub), 7),
        }

    comparison = {}
    if bl["total_cost"]:
        comparison["cost_saving_pct"] = round(100 * (1 - nr["total_cost"] / bl["total_cost"]), 1)
    if bl["avg_latency_ms"]:
        comparison["latency_change_pct"] = round(100 * (nr["avg_latency_ms"] / bl["avg_latency_ms"] - 1), 1)
    comparison["accuracy_diff_points"] = round(100 * (nr["accuracy"] - bl["accuracy"]), 1)
    return {"neuroroute": nr, "baseline": bl, "comparison": comparison, "by_category": by_category}


# ---------- running ----------
def load_testset(split: str) -> list[dict]:
    items = [json.loads(line) for line in TESTSET.read_text(encoding="utf-8").splitlines() if line.strip()]
    return items if split == "all" else [i for i in items if i["split"] == split]


def evaluate_item(item: dict, router, llm, retriever, settings) -> dict:
    row = {"id": item["id"], "category": item["category"], "question": item["question"],
           "keywords": " ; ".join(item["keywords"])}
    for prefix, fn in (("nr", lambda: router.run(item["question"])),
                       ("bl", lambda: run_baseline(llm, retriever, settings, item["question"]))):
        try:
            r = fn()
            row.update({
                f"{prefix}_answer": r["answer"],
                f"{prefix}_correct": is_correct(r["answer"], item["keywords"]),
                f"{prefix}_latency_ms": r["latency_ms"],
                f"{prefix}_cost": r["cost"],
                f"{prefix}_llm_calls": r["llm_calls"],
                f"{prefix}_error": "",
            })
            if prefix == "nr":
                row.update({
                    "nr_path": " → ".join(r["path"]),
                    "nr_start_level": r["path"][0] if r["path"] else "",
                    "nr_final_level": r["final_level"],
                    "nr_escalations": r["escalations"],
                    "nr_confidence": r["confidence"],
                    "nr_stop_reason": r["stop_reason"],
                })
        except Exception as exc:  # keep going; an error counts as a wrong answer
            row.update({f"{prefix}_answer": "", f"{prefix}_correct": False, f"{prefix}_latency_ms": 0.0,
                        f"{prefix}_cost": 0.0, f"{prefix}_llm_calls": 0, f"{prefix}_error": repr(exc)})
            if prefix == "nr":
                row.update({"nr_path": "", "nr_start_level": "", "nr_final_level": "", "nr_escalations": 0,
                            "nr_confidence": None, "nr_stop_reason": ""})
    return row


def main() -> None:
    import pandas as pd

    from .factory import build

    parser = argparse.ArgumentParser(description="Compare NeuroRoute with the fixed baseline.")
    parser.add_argument("--split", choices=["dev", "test", "all"], default="test")
    parser.add_argument("--limit", type=int, default=0, help="only run the first N questions")
    parser.add_argument("--delay", type=float, default=1.0, help="seconds to wait between questions (rate limits)")
    args = parser.parse_args()

    settings, llm, retriever, router = build()
    items = load_testset(args.split)
    if args.limit:
        items = items[: args.limit]

    rows = []
    for i, item in enumerate(items, 1):
        row = evaluate_item(item, router, llm, retriever, settings)
        rows.append(row)
        mark = lambda ok: "✓" if ok else "✗"  # noqa: E731
        print(f"[{i}/{len(items)}] {item['id']}  NR {mark(row['nr_correct'])} {row['nr_path']:<28} "
              f"BL {mark(row['bl_correct'])}  {row['nr_error'] or row['bl_error']}")
        time.sleep(args.delay)

    summary = build_summary(rows)
    summary["meta"] = {
        "split": args.split, "questions": len(rows), "run_at": datetime.now().isoformat(timespec="seconds"),
        "models": {"small": settings.small.name, "medium": settings.medium.name, "large": settings.large.name},
        "confidence_threshold": settings.confidence_threshold,
        "retrieval_threshold": settings.retrieval_threshold,
        "note": "Costs are estimates from the per-token prices in config/.env.",
    }

    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    pd.DataFrame(rows).to_csv(RESULTS_DIR / f"eval_{args.split}_{stamp}.csv", index=False)
    (RESULTS_DIR / f"summary_{args.split}_{stamp}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + json.dumps({k: summary[k] for k in ("neuroroute", "baseline", "comparison")}, indent=2))
    print(f"\nSaved results to {RESULTS_DIR}/ (eval_{args.split}_{stamp}.csv, summary_{args.split}_{stamp}.json)")


if __name__ == "__main__":
    main()
