"""Replay Benchmark for Semantic Cache: Hit Rate, Latency (p50/p95), and Token Savings.

Replays `benchmark_workload.json` (120 queries) against the live API endpoint
or directly against `GeminiSemanticCache`, logs `cache_hit`, `latency_ms`,
`prompt_tokens`, and `completion_tokens`, prints a summary table, verifies
`hit p95 < miss p95`, and exports `benchmark_report.json`.

Usage:
    python benchmark_cache.py --url http://localhost:3000/api/cache/query
"""

from __future__ import annotations

import argparse
import json
import math
import time
import urllib.request
from pathlib import Path
from typing import Any


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 2)


def post_query(url: str, prompt: str, tenant_id: str) -> dict[str, Any]:
    payload = json.dumps({
        "prompt": prompt,
        "tenantOrUserId": tenant_id,
    }).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark semantic cache hit rate, latency, and tokens.")
    parser.add_argument("--workload", default="benchmark_workload.json")
    parser.add_argument("--url", default="http://localhost:3000/api/cache/query")
    parser.add_argument("--tenant", default="benchmark-runner")
    parser.add_argument("--out", default="benchmark_report.json")
    args = parser.parse_args()

    workload: list[dict[str, Any]] = json.loads(Path(args.workload).read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []

    hit_lat: list[float] = []
    exact_lat: list[float] = []
    sem_lat: list[float] = []
    miss_lat: list[float] = []
    all_lat: list[float] = []

    prompt_used = completion_used = 0
    prompt_saved = completion_saved = 0

    for item in workload:
        t0 = time.perf_counter()
        res = post_query(args.url, item["prompt"], args.tenant)
        roundtrip_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        status = res.get("cache_status", "MISS")
        is_hit = status in ("EXACT_HIT", "SEMANTIC_HIT")
        latency_ms = float(res.get("latency_ms", roundtrip_ms))

        pt = int(res.get("prompt_tokens", 0))
        ct = int(res.get("completion_tokens", 0))
        spt = int(res.get("saved_prompt_tokens", 0))
        sct = int(res.get("saved_completion_tokens", 0))

        all_lat.append(latency_ms)
        if is_hit:
            hit_lat.append(latency_ms)
            prompt_saved += spt
            completion_saved += sct
            if status == "EXACT_HIT":
                exact_lat.append(latency_ms)
            else:
                sem_lat.append(latency_ms)
        else:
            miss_lat.append(latency_ms)
            prompt_used += pt
            completion_used += ct

        rows.append({
            "id": item["id"],
            "intent": item.get("intent"),
            "prompt": item["prompt"],
            "cache_hit": is_hit,
            "cache_status": status,
            "matched_query": res.get("matched_query"),
            "similarity_score": res.get("similarity_score"),
            "latency_ms": latency_ms,
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "saved_tokens": spt + sct,
        })

    total = len(rows)
    hit_rate = (len(hit_lat) / total * 100.0) if total else 0.0
    used_total = prompt_used + completion_used
    saved_total = prompt_saved + completion_saved
    baseline_total = used_total + saved_total
    savings_pct = (saved_total / baseline_total * 100.0) if baseline_total else 0.0

    hit_p95 = percentile(hit_lat, 95)
    miss_p95 = percentile(miss_lat, 95)

    print(f"\nBENCHMARK SUMMARY ({total} queries)")
    print("-" * 70)
    print(f"{'GROUP':<16} {'COUNT':>6} {'SHARE':>7} {'P50 MS':>10} {'P95 MS':>10}")
    print("-" * 70)
    for label, vals in [
        ("All Hits", hit_lat),
        ("Exact Hits", exact_lat),
        ("Semantic Hits", sem_lat),
        ("Misses", miss_lat),
        ("Overall", all_lat),
    ]:
        share = (len(vals) / total * 100.0) if total else 0.0
        print(f"{label:<16} {len(vals):>6} {share:>6.1f}% {percentile(vals, 50):>10.2f} {percentile(vals, 95):>10.2f}")
    print("-" * 70)
    print(f"Hit Rate              : {hit_rate:.1f}% ({len(hit_lat)}/{total})")
    print(f"Tokens Used (misses)  : {used_total} (prompt {prompt_used} + completion {completion_used})")
    print(f"Est. Tokens Saved     : {saved_total} ({savings_pct:.1f}% reduction vs uncached baseline)")
    print(f"hit p95 < miss p95    : {'PASS' if hit_p95 < miss_p95 else 'FAIL'} ({hit_p95:.2f} ms vs {miss_p95:.2f} ms)")

    Path(args.out).write_text(
        json.dumps(
            {
                "total_queries": total,
                "hit_rate": round(hit_rate, 1),
                "hit_p50_ms": percentile(hit_lat, 50),
                "hit_p95_ms": hit_p95,
                "miss_p50_ms": percentile(miss_lat, 50),
                "miss_p95_ms": miss_p95,
                "tokens_used": used_total,
                "tokens_saved": saved_total,
                "savings_pct": round(savings_pct, 1),
                "results": rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved report to {args.out}")


if __name__ == "__main__":
    main()
