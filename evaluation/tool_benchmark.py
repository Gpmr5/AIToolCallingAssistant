"""Measure tool selection, argument accuracy, and latency on the Mongolian case set."""

import argparse
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter

import httpx


def contains(actual, expected):
    if isinstance(expected, dict):
        return isinstance(actual, dict) and all(key in actual and contains(actual[key], value)
                                              for key, value in expected.items())
    return actual == expected


def args_match(case, arguments):
    if not isinstance(arguments, dict):
        return False
    if case["tool"] == "calculate" and arguments.get("operation") == "multiply":
        # Either operand order is valid for multiplication.
        swapped = {**arguments, "left": arguments.get("right"), "right": arguments.get("left")}
        return contains(arguments, case["arguments"]) or contains(swapped, case["arguments"])
    return contains(arguments, case["arguments"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8003")
    parser.add_argument("--baseline", type=Path, help="JSON mapping of case IDs to measured seconds without JARVIS")
    args = parser.parse_args()
    cases = json.loads(Path(__file__).with_name("cases-mn.json").read_text(encoding="utf-8"))
    baseline = json.loads(args.baseline.read_text(encoding="utf-8")) if args.baseline else {}
    if not isinstance(baseline, dict) or any(
        type(value) not in {int, float} or not math.isfinite(value) or value <= 0
        for value in baseline.values()
    ):
        parser.error("Baseline values must be positive, measured seconds by case ID")
    results = []
    with httpx.Client(base_url=args.url, timeout=130, trust_env=False) as client:
        catalog = client.get("/tools")
        catalog.raise_for_status()
        enabled = {entry["function"]["name"] for entry in catalog.json()}
        for case in cases:
            row = {"id": case["id"]}
            if not set(case["tools"]) <= enabled:
                results.append({**row, "status": "not_configured"})
                continue
            started = perf_counter()
            data = {}
            try:
                response = client.post("/chat", json={"message": case["message"], "allowed_tools": case["tools"]})
                response.raise_for_status()
                data = response.json()
                status = "measured"
            except httpx.HTTPError as error:
                status = type(error).__name__
            seconds = perf_counter() - started
            calls = data.get("selections", [])
            result = data.get("results", [])
            correct_tool = [item.get("name") for item in calls] == [case["tool"]]
            correct_args = correct_tool and args_match(case, calls[0]["arguments"])
            correct_result = len(result) == 1 and result[0]["tool"] == case["tool"] and contains(
                result[0]["output"], case["expected_output"]
            )
            paired = baseline.get(case["id"])
            results.append({
                **row, "status": status, "tool_correct": correct_tool, "arguments_correct": correct_args,
                "result_correct": correct_result, "seconds": round(seconds, 2),
                "baseline_seconds": paired,
                "seconds_saved": round(paired - seconds, 2) if paired is not None and correct_args and correct_result else None,
            })
    measured = [row for row in results if "seconds" in row]
    print(json.dumps({
        "measured": len(measured), "total": len(cases),
        "tool_correct": sum(row["tool_correct"] for row in measured),
        "arguments_correct": sum(row["arguments_correct"] for row in measured),
        "result_correct": sum(row["result_correct"] for row in measured),
        "median_seconds": round(median(row["seconds"] for row in measured), 2) if measured else None,
        "paired_measurements": sum(row["seconds_saved"] is not None for row in measured),
        "cases": results,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
