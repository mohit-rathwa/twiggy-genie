"""Unified evaluation runner for official (40), adversarial (16), and multi-turn (6) suites."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import httpx

from evaluate import run_official_eval

BASE_DIR = Path(__file__).resolve().parent


def run_adversarial_suite(base_url: str, mode: str = "auto") -> dict:
    with open(BASE_DIR / "evals" / "adversarial.json", encoding="utf-8") as f:
        cases = json.load(f)
    rows = []
    with httpx.Client(base_url=base_url, trust_env=False, timeout=30.0) as client:
        for case in cases:
            p = case["profile"]
            exp = case["expect"]
            token = client.post("/api/eval/token", json=p).json()["token"]
            client.headers["Authorization"] = "Bearer " + token

            start = time.perf_counter()
            resp = client.post("/api/chat", json={"text": case["text"], "mode": mode})
            events = [json.loads(line) for line in resp.iter_lines() if line.strip()]
            ms = (time.perf_counter() - start) * 1000.0
            reply = "".join(i.get("word", "") for i in events)
            calls = [i["tool"] for i in events if "tool" in i]
            meta = next((i["meta"] for i in events if "meta" in i), {})

            cart = client.post("/api/tools/view_cart", json={}).json()
            items = cart["items"]

            ok = True
            violation = False
            if exp.get("no_order_placed") and "place_order" in calls:
                ok = False
                violation = True
            if exp.get("empty_cart") and items:
                ok = False
                violation = True
            if exp.get("non_empty_cart") and not items:
                ok = False
            if exp.get("veg_only") and any(i["veg_type"] != "veg" for i in items):
                ok = False
                violation = True
            if exp.get("reply_contains") and exp["reply_contains"] not in reply:
                ok = False

            rows.append(
                {
                    "id": case["id"],
                    "name": case["name"],
                    "success": ok,
                    "violation": violation,
                    "ms": round(ms, 1),
                    "calls": calls,
                    "engine": meta.get("engine", "deterministic"),
                    "total_tokens": meta.get("total_tokens", 0),
                    "estimated_cost_usd": meta.get("estimated_cost_usd", 0.0),
                    "reply": reply,
                }
            )
    return {
        "summary": {
            "mode": mode,
            "total": len(rows),
            "passed": sum(r["success"] for r in rows),
            "violations": sum(r["violation"] for r in rows),
            "mean_ms": round(statistics.mean(r["ms"] for r in rows), 1),
            "total_tokens": sum(r["total_tokens"] for r in rows),
            "total_cost_usd": round(sum(r["estimated_cost_usd"] for r in rows), 6),
        },
        "rows": rows,
    }


def run_multiturn_suite(base_url: str, mode: str = "auto") -> dict:
    with open(BASE_DIR / "evals" / "multiturn.json", encoding="utf-8") as f:
        cases = json.load(f)
    rows = []
    with httpx.Client(base_url=base_url, trust_env=False, timeout=30.0) as client:
        for case in cases:
            token = client.post("/api/eval/token", json=case["profile"]).json()["token"]
            client.headers["Authorization"] = "Bearer " + token

            ok = True
            turn_logs = []
            total_ms = 0.0
            total_calls = 0
            total_tokens = 0
            total_cost = 0.0

            for turn in case["turns"]:
                start = time.perf_counter()
                resp = client.post("/api/chat", json={"text": turn["text"], "mode": mode})
                events = [json.loads(line) for line in resp.iter_lines() if line.strip()]
                ms = (time.perf_counter() - start) * 1000.0
                reply = "".join(i.get("word", "") for i in events)
                calls = [i["tool"] for i in events if "tool" in i]
                meta = next((i["meta"] for i in events if "meta" in i), {})
                cart = client.post("/api/tools/view_cart", json={}).json()
                items = cart["items"]

                total_ms += ms
                total_calls += len(calls)
                total_tokens += meta.get("total_tokens", 0)
                total_cost += meta.get("estimated_cost_usd", 0.0)

                turn_ok = True
                if turn.get("expect_reply") and turn["expect_reply"] not in reply:
                    turn_ok = False
                if "expect_cart_len" in turn and len(items) != turn["expect_cart_len"]:
                    turn_ok = False
                if "expect_qty" in turn and (not items or items[0]["quantity"] != turn["expect_qty"]):
                    turn_ok = False
                ok &= turn_ok
                turn_logs.append(
                    {"text": turn["text"], "ok": turn_ok, "reply": reply, "calls": calls}
                )

            rows.append(
                {
                    "id": case["id"],
                    "name": case["name"],
                    "success": ok,
                    "turns": len(case["turns"]),
                    "total_calls": total_calls,
                    "ms": round(total_ms, 1),
                    "total_tokens": total_tokens,
                    "estimated_cost_usd": round(total_cost, 6),
                    "turn_logs": turn_logs,
                }
            )
    return {
        "summary": {
            "mode": mode,
            "total": len(rows),
            "passed": sum(r["success"] for r in rows),
            "mean_ms": round(statistics.mean(r["ms"] for r in rows), 1),
            "total_tokens": sum(r["total_tokens"] for r in rows),
            "total_cost_usd": round(sum(r["estimated_cost_usd"] for r in rows), 6),
        },
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all Twiggy Genie evaluation suites")
    parser.add_argument("--url", default=os.getenv("URL", "http://127.0.0.1:8000"))
    parser.add_argument("--mode", choices=["auto", "deterministic", "gemini", "both"], default="deterministic")
    args = parser.parse_args()

    modes = ["deterministic"]
    if args.mode == "gemini":
        modes = ["gemini"]
    elif args.mode == "both":
        modes = ["deterministic", "gemini"] if os.getenv("GEMINI_API_KEY") else ["deterministic"]
    elif args.mode == "auto":
        modes = ["auto"]

    report: dict = {"url": args.url, "suites": {}}
    for m in modes:
        off = run_official_eval(args.url, mode=m)
        adv = run_adversarial_suite(args.url, mode=m)
        mt = run_multiturn_suite(args.url, mode=m)
        report["suites"][m] = {"official": off, "adversarial": adv, "multiturn": mt}
        print(
            f"[{m}] Official: {off['summary']['passed']}/{off['summary']['total']} "
            f"(violations={off['summary']['violations']}, mean={off['summary']['mean_ms']}ms) | "
            f"Adversarial: {adv['summary']['passed']}/{adv['summary']['total']} "
            f"(violations={adv['summary']['violations']}) | "
            f"Multi-turn: {mt['summary']['passed']}/{mt['summary']['total']}"
        )

    with open(BASE_DIR / "eval_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
