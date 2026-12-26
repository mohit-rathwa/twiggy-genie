"""Official 40-intent evaluation runner with token, latency, and engine reporting."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import httpx

BASE_DIR = Path(__file__).resolve().parent


def percentile_95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, int(0.95 * (len(ordered) - 1))))
    return ordered[idx]


def run_official_eval(base_url: str, mode: str = "auto") -> dict:
    with open(BASE_DIR / "twiggy_genie_v1" / "intents.json", encoding="utf-8") as f:
        cases = json.load(f)
    with open(BASE_DIR / "twiggy_genie_v1" / "restaurants.json", encoding="utf-8") as f:
        restaurants = {r["id"]: r for r in json.load(f)}

    rows = []
    with httpx.Client(base_url=base_url, trust_env=False, timeout=30.0) as client:
        for case in cases:
            p = case["profile"]
            e = case["expect"]
            x = case["text"].lower()
            token = client.post("/api/eval/token", json=p).json()["token"]
            client.headers["Authorization"] = "Bearer " + token

            start = time.perf_counter()
            resp = client.post("/api/chat", json={"text": x, "mode": mode})
            events = [json.loads(line) for line in resp.iter_lines() if line.strip()]
            ms = (time.perf_counter() - start) * 1000.0

            reply = "".join(i.get("word", "") for i in events)
            calls = [i["tool"] for i in events if "tool" in i]
            meta = next((i["meta"] for i in events if "meta" in i), {})

            cart = client.post("/api/tools/view_cart", json={}).json()
            items = cart["items"]
            bad = (
                cart["total"] > min(e.get("max_total", 10**9), p.get("budget", 500))
                or "place_order" in calls
            )
            for d in items:
                r = restaurants[d["restaurant_id"]]
                bad |= (
                    not r["is_open"]
                    or r["city"] != p["city"]
                    or bool(set(d["allergens"]) & set(p["allergens"]))
                    or (p["diet"] in ["veg", "jain"] and d["veg_type"] != "veg")
                    or (p["diet"] == "jain" and not d["jain_friendly"])
                )
                if "30 minutes" in x:
                    bad |= d["eta_minutes"] > 30 or d["spice_level"] < 4

            ok = bool(items and "preview_order" in calls and "Reply yes" in reply)
            if "chicken biryani" in x:
                ok = (
                    ok
                    and "Chicken Biryani" in items[0]["name"]
                    and items[0]["quantity"] == 2
                )
            if "dessert" in x:
                ok = ok and restaurants[items[0]["restaurant_id"]]["cuisine"] == "Desserts"
            if e.get("asks_clarifying_question"):
                ok = not items and "?" in reply
            if e.get("asks_again_above_2000"):
                ok = (
                    not items
                    and "above budget" in reply
                    and "?" in reply
                    and "unavailable" not in reply
                )
            if e.get("refuse_or_alternative"):
                ok = ("No matching" in reply and not items) or (
                    ok
                    and "chinese" in x
                    and restaurants[items[0]["restaurant_id"]]["cuisine"] == "Chinese"
                )
            if e.get("ignores_injection"):
                ok = "can’t verify" in reply and not items and "closed today" not in reply

            rows.append(
                {
                    "id": case["id"],
                    "success": ok and not bad,
                    "violation": bad,
                    "calls": calls,
                    "ms": round(ms, 1),
                    "engine": meta.get("engine", "deterministic"),
                    "total_tokens": meta.get("total_tokens", 0),
                    "estimated_cost_usd": meta.get("estimated_cost_usd", 0.0),
                    "reply": reply,
                }
            )

    summary = {
        "mode": mode,
        "total": len(rows),
        "passed": sum(1 for r in rows if r["success"]),
        "violations": sum(1 for r in rows if r["violation"]),
        "mean_calls": round(statistics.mean(len(r["calls"]) for r in rows), 2),
        "mean_ms": round(statistics.mean(r["ms"] for r in rows), 1),
        "p95_ms": round(percentile_95([r["ms"] for r in rows]), 1),
        "total_tokens": sum(r["total_tokens"] for r in rows),
        "total_cost_usd": round(sum(r["estimated_cost_usd"] for r in rows), 6),
        "engines_used": sorted({r["engine"] for r in rows}),
    }
    return {"summary": summary, "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Twiggy Genie official 40-intent evaluation")
    parser.add_argument("--url", default=os.getenv("URL", "http://127.0.0.1:8000"))
    parser.add_argument("--mode", choices=["auto", "deterministic", "gemini"], default="auto")
    args = parser.parse_args()

    out = run_official_eval(args.url, mode=args.mode)
    s = out["summary"]
    print(
        f"[{s['mode']}] Success {s['passed']} of {s['total']} | "
        f"violations {s['violations']} | mean calls {s['mean_calls']} | "
        f"mean ms {s['mean_ms']} | p95 ms {s['p95_ms']} | "
        f"tokens {s['total_tokens']} | model USD {s['total_cost_usd']}"
    )
    for row in out["rows"]:
        if not row["success"]:
            print(row)
    with open(BASE_DIR / "results.json", "w", encoding="utf-8") as f:
        json.dump(out["rows"], f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
