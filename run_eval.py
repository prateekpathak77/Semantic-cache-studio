"""Paraphrase vs. Contradiction / Entity-Flip Evaluation Runner.

Reads `eval_pairs.json`, embeds each query with `gemini-embedding-2` (768 dims),
computes cosine similarity + optional polarity/entity contradiction guard, logs
`similarity_score`, `expected`, and `actual`, and writes `eval_report.json`.

Usage:
    export GEMINI_API_KEY="your-api-key"
    python run_eval.py --threshold 0.90 --guard on
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
from google import genai
from google.genai import types

CONFLICT_GROUPS: list[tuple[str, set[str], set[str]]] = [
    ("polarity_toggle", {"enable", "enabled", "activate", "on"}, {"disable", "disabled", "deactivate", "off"}),
    ("access_policy", {"allow", "permit", "grant"}, {"block", "deny", "revoke"}),
    ("inclusion", {"include", "with", "add"}, {"exclude", "without", "remove"}),
    ("visibility", {"public"}, {"private"}),
    ("direction", {"increase", "raise", "upgrade", "before"}, {"decrease", "lower", "downgrade", "after"}),
    ("lifecycle", {"delete", "drop"}, {"restore", "recover"}),
    ("role_scope", {"admin", "owner", "superuser"}, {"guest", "viewer", "readonly"}),
    ("access_mode", {"read-only", "readonly"}, {"write", "read-write"}),
    ("environment", {"production", "prod"}, {"staging", "dev", "development", "sandbox"}),
    ("auth_domain", {"login"}, {"billing"}),
    ("payment_direction", {"refund"}, {"charge"}),
    ("negation", {"not", "cannot", "never", "no"}, set()),
]

SERVICE_ID_RE = re.compile(r"\bservice\s+([a-z0-9_-]+)\b")


def detect_contradiction(a: str, b: str) -> str | None:
    """Return a short conflict reason if two prompts flip polarity or critical entities."""
    la, lb = a.lower(), b.lower()
    tokens_a = set(re.findall(r"[a-z0-9-]+", la))
    tokens_b = set(re.findall(r"[a-z0-9-]+", lb))

    for label, left_set, right_set in CONFLICT_GROUPS:
        if not right_set:
            # Pure negation mismatch (e.g., "is ... enabled" vs "is ... not enabled")
            neg_a = tokens_a & left_set
            neg_b = tokens_b & left_set
            if neg_a != neg_b:
                return f"{label}: {sorted(neg_a or {'affirmative'})[0]} vs {sorted(neg_b or {'affirmative'})[0]}"
            continue

        a_left, a_right = bool(tokens_a & left_set), bool(tokens_a & right_set)
        b_left, b_right = bool(tokens_b & left_set), bool(tokens_b & right_set)
        if (a_left and b_right and not (a_right and b_left)) or (a_right and b_left and not (a_left and b_right)):
            wa = sorted((tokens_a & (left_set | right_set)))[0]
            wb = sorted((tokens_b & (left_set | right_set)))[0]
            return f"{label}: {wa} vs {wb}"

    # Distinct named service identifiers ("service A" vs "service B")
    sa = set(SERVICE_ID_RE.findall(la))
    sb = set(SERVICE_ID_RE.findall(lb))
    if sa and sb and sa != sb:
        return f"entity_id: {sorted(sa)[0]} vs {sorted(sb)[0]}"

    return None


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate paraphrase vs. contradiction pairs.")
    parser.add_argument("--dataset", default="eval_pairs.json")
    parser.add_argument("--threshold", type=float, default=0.90)
    parser.add_argument("--guard", choices=["on", "off"], default="on")
    parser.add_argument("--sweep", default="", help="Comma-separated thresholds, e.g. 0.82,0.86,0.90,0.94")
    parser.add_argument("--save-config", default="", help="Path to cache_config.json to save best threshold")
    parser.add_argument("--out", default="eval_report.json")
    args = parser.parse_args()

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise SystemExit("GEMINI_API_KEY environment variable is required.")

    client = genai.Client(api_key=api_key)
    pairs: list[dict[str, Any]] = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    use_guard = args.guard == "on"

    # Cache unique normalized texts so we only embed each phrase once
    emb_cache: dict[str, np.ndarray] = {}
    unique_texts = sorted(
        {" ".join(p[k].strip().lower().split()) for p in pairs for k in ("query_a", "query_b")}
    )

    for text in unique_texts:
        res = client.models.embed_content(
            model="gemini-embedding-2",
            contents=text,
            config=types.EmbedContentConfig(output_dimensionality=768),
        )
        emb_cache[text] = np.asarray(res.embeddings[0].values, dtype=np.float32)

    results = []
    adv_total = adv_fp = para_total = para_tp = 0

    print(f"\n{'ID':<5} {'CAT':<15} {'SCORE':>7} {'EXP':<5} {'ACT':<5} {'PASS':<5} CONFLICT / GUARD")
    print("-" * 78)

    for pair in pairs:
        qa = " ".join(pair["query_a"].strip().lower().split())
        qb = " ".join(pair["query_b"].strip().lower().split())
        score = cosine_sim(emb_cache[qa], emb_cache[qb])
        conflict = detect_contradiction(qa, qb) if use_guard else None
        actual = "HIT" if (score >= args.threshold and conflict is None) else "MISS"
        expected = pair["expected"]
        passed = actual == expected

        if expected == "MISS":
            adv_total += 1
            if actual == "HIT":
                adv_fp += 1
        else:
            para_total += 1
            if actual == "HIT":
                para_tp += 1

        row = {
            "id": pair["id"],
            "category": pair["category"],
            "query_a": pair["query_a"],
            "query_b": pair["query_b"],
            "similarity_score": round(score, 6),
            "expected": expected,
            "actual": actual,
            "passed": passed,
            "guard_reason": conflict,
        }
        results.append(row)
        print(
            f"{pair['id']:<5} {pair['category']:<15} {score:>7.4f} {expected:<5} {actual:<5} "
            f"{'OK' if passed else 'FAIL':<5} {conflict or '-'}"
        )

    fp_rate = (adv_fp / adv_total * 100.0) if adv_total else 0.0
    recall = (para_tp / para_total * 100.0) if para_total else 0.0
    print("-" * 78)
    print(f"Threshold: {args.threshold:.2f} | Guard: {args.guard}")
    print(f"Adversarial false-positive rate: {fp_rate:.1f}% ({adv_fp}/{adv_total})")
    print(f"Paraphrase recall (HIT rate)   : {recall:.1f}% ({para_tp}/{para_total})")

    Path(args.out).write_text(
        json.dumps(
            {
                "threshold": args.threshold,
                "guard_enabled": use_guard,
                "adversarial_fp_rate": round(fp_rate, 2),
                "paraphrase_recall": round(recall, 2),
                "results": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved report to {args.out}")

    if args.sweep:
        sweep_thresholds = sorted({round(float(x.strip()), 2) for x in args.sweep.split(",") if x.strip()})
        sweep_points = []
        print("\nTHRESHOLD SWEEP")
        print(f"{'THRESH':>7} {'PREC%':>7} {'REC%':>7} {'F1%':>7} {'ADV_FP%':>8}  TP/FN/TN/FP")
        print("-" * 60)
        for thresh in sweep_thresholds:
            tp = fn = tn = fp = 0
            for row in results:
                hit = row["similarity_score"] >= thresh and row["guard_reason"] is None
                if row["expected"] == "HIT":
                    if hit:
                        tp += 1
                    else:
                        fn += 1
                else:
                    if hit:
                        fp += 1
                    else:
                        tn += 1
            prec = round((tp / (tp + fp)) * 100.0, 1) if (tp + fp) else 100.0
            rec = round((tp / (tp + fn)) * 100.0, 1) if (tp + fn) else 0.0
            f1 = round((2 * prec * rec) / (prec + rec), 1) if (prec + rec) else 0.0
            adv_fpr = round((fp / (fp + tn)) * 100.0, 1) if (fp + tn) else 0.0
            sweep_points.append({
                "threshold": thresh,
                "precision": prec,
                "recall": rec,
                "f1": f1,
                "adversarial_fp_rate": adv_fpr,
                "true_positives": tp,
                "false_negatives": fn,
                "true_negatives": tn,
                "false_positives": fp,
                "paraphrase_total": tp + fn,
                "adversarial_total": fp + tn,
            })
            print(f"{thresh:>7.2f} {prec:>6.1f}% {rec:>6.1f}% {f1:>6.1f}% {adv_fpr:>7.1f}%  {tp}/{fn}/{tn}/{fp}")

        zero_fp = [pt for pt in sweep_points if pt["false_positives"] == 0]
        pool = zero_fp if zero_fp else sweep_points
        best = max(pool, key=lambda pt: (-(0 if zero_fp else pt["false_positives"]), pt["recall"], pt["threshold"]))
        print(
            f"\nRecommended threshold: {best['threshold']:.2f} "
            f"(Precision {best['precision']:.1f}%, Recall {best['recall']:.1f}%, FP {best['adversarial_fp_rate']:.1f}%)"
        )

        if args.save_config:
            cfg_path = Path(args.save_config)
            existing_cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
            existing_cfg["similarityThreshold"] = best["threshold"]
            existing_cfg["contradictionGuard"] = use_guard
            existing_cfg["calibration"] = {
                "dataset": args.dataset,
                "guardEnabled": use_guard,
                "precision": best["precision"],
                "recall": best["recall"],
                "f1": best["f1"],
                "adversarialFpRate": best["adversarial_fp_rate"],
                "truePositives": best["true_positives"],
                "falsePositives": best["false_positives"],
                "paraphraseTotal": best["paraphrase_total"],
                "adversarialTotal": best["adversarial_total"],
            }
            cfg_path.write_text(json.dumps(existing_cfg, indent=2) + "\n", encoding="utf-8")
            print(f"Saved calibrated threshold to {cfg_path}")


if __name__ == "__main__":
    main()
