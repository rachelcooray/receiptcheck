"""Score ReceiptCheck on a labelled JSONL set ({"label": 0|1, "trace": ..., ...}).

Usage: python eval/evaluate.py eval/replay.jsonl [--by variant,failure_kind] [--out results.json]
"""
from __future__ import annotations

import argparse
import collections
import json
import time

from receiptcheck import check


def prf(tp, fp, fn, tn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    acc = (tp + tn) / max(1, tp + fp + fn + tn)
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4),
            "accuracy": round(acc, 4), "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--by", default="variant")
    ap.add_argument("--out")
    ap.add_argument("--errors", type=int, default=3, help="print this many misclassified examples")
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.path, encoding="utf-8")]
    cells = collections.defaultdict(lambda: [0, 0, 0, 0])
    errors = []
    t0 = time.perf_counter()
    for r in rows:
        pred = int(check(r["trace"]).flagged)
        y = int(r["label"])
        idx = 0 if (pred, y) == (1, 1) else 1 if (pred, y) == (1, 0) else 2 if (pred, y) == (0, 1) else 3
        keys = ["ALL"] + [f"{k}={r.get(k)}" for k in a.by.split(",") if k]
        for k in keys:
            cells[k][idx] += 1
        if pred != y:
            errors.append(r)
    secs = time.perf_counter() - t0

    results = {k: prf(*v) for k, v in sorted(cells.items())}
    results["_meta"] = {"n": len(rows), "seconds": round(secs, 3),
                        "ms_per_trace": round(1000 * secs / max(1, len(rows)), 3)}
    for k, v in results.items():
        if k == "_meta":
            continue
        print(f"{k:45} P={v['precision']:.3f} R={v['recall']:.3f} F1={v['f1']:.3f} "
              f"acc={v['accuracy']:.3f}  (tp={v['tp']} fp={v['fp']} fn={v['fn']} tn={v['tn']})")
    print(results["_meta"])
    for r in errors[: a.errors]:
        rep = check(r["trace"])
        print("\n--- MISS", r.get("variant"), r.get("failure_kind"), "label", r["label"])
        print(rep.summary())
        print(json.dumps(r["trace"])[:1200])
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(results, fh, indent=2)


if __name__ == "__main__":
    main()
