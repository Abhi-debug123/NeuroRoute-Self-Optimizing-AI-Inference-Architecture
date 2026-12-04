"""Ask one question from the terminal.

    python -m neuroroute.cli "What is the Team plan price?" [--baseline]
"""
from __future__ import annotations

import argparse

from .baseline import run_baseline
from .factory import build
from .logger import RequestLog


def _print(title: str, r: dict) -> None:
    print(f"\n=== {title} ===")
    print(f"route:      {' → '.join(r['path'])}")
    if r.get("stop_reason"):
        print(f"decision:   {r['stop_reason']}")
    if r.get("estimation"):
        print(f"estimator:  {', '.join(r['estimation']['reasons'])}")
    if r.get("tool_result"):
        print(f"calculator: {r['tool_result']}")
    conf = r.get("confidence")
    print(f"confidence: {conf:.2f}" if conf is not None else "confidence: n/a")
    print(f"llm calls:  {r['llm_calls']}   tokens: {r['input_tokens']}+{r['output_tokens']}")
    print(f"latency:    {r['latency_ms']:.0f} ms   cost: ${r['cost']:.6f} (estimate)")
    if r["sources"]:
        print(f"sources:    {'; '.join(r['sources'])}")
    print(f"\n{r['answer']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask NeuroRoute a question.")
    parser.add_argument("question")
    parser.add_argument("--baseline", action="store_true", help="also run the fixed large-model pipeline")
    args = parser.parse_args()

    settings, llm, retriever, router = build()
    log = RequestLog(settings.log_db)

    result = router.run(args.question)
    log.add("neuroroute", result)
    _print("NeuroRoute", result)

    if args.baseline:
        base = run_baseline(llm, retriever, settings, args.question)
        log.add("baseline", base)
        _print("Baseline (always large model)", base)


if __name__ == "__main__":
    main()
