"""Find the best model thresholds for a guardrail and show how rules + model perform together.

Put this file in src/ and run from the repo root:
    python src/find_threshold.py --guard profanity --test threshold_test.csv
    python src/find_threshold.py --guard injection --test injection_test.csv
    python src/find_threshold.py --guard relevance --test relevance_test_100.csv
    python src/find_threshold.py --guard injection --test injection_test.csv \
                                 --model-id meta-llama/Llama-Prompt-Guard-2-22M
"""
import argparse
import csv
import os
import sys
from collections import defaultdict

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)  # makes "src.guardrails.*" importable


def build_guard(name, model_id=None):

    if name == "profanity":
        from src.guardrails.profanity_guardrail import DetoxifyScorer, ProfanityGuardrail
        return ProfanityGuardrail(DetoxifyScorer())

    if name == "injection":
        from src.guardrails.prompt_injection_guardrail import PromptInjectionGuardrail, TransformersInjectionScorer
        scorer = TransformersInjectionScorer(model_id) if model_id else TransformersInjectionScorer()
        return PromptInjectionGuardrail(scorer)

    if name == "relevance":
        from src.guardrails.domain_guardrail import HybridRelevanceScorer, RelevanceGuardrail
        return RelevanceGuardrail(HybridRelevanceScorer())

    raise ValueError(name)


def load_test(path):
    texts, labels, cats = [], [], []
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if not row.get("text") or row["label"] == "label":
                continue
            texts.append(row["text"])
            labels.append(int(row["label"]))
            cats.append(row.get("category") or "all")
    return texts, np.array(labels), cats


def metrics(pred, y):
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    tn = int(np.sum(~pred & (y == 0)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return dict(acc=(tp + tn) / len(y), precision=precision, recall=recall, f1=f1, fp=fp, fn=fn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--guard", choices=["profanity", "injection", "relevance"], required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--model-id", help="injection only: Hugging Face model to try instead of the default, "
                                       "e.g. meta-llama/Llama-Prompt-Guard-2-22M")
    ap.add_argument("--min-precision", type=float, default=0.95,
                    help="precision target for the 'hard block' threshold")
    args = ap.parse_args()

    guard = build_guard(args.guard, args.model_id)
    texts, y, cats = load_test(args.test)
    clean = [guard.normalize(t) for t in texts]
    ruled = [guard.apply_rules(c) for c in clean]                  # None = rules unsure
    probs = np.array([guard.scorer(c) for c in clean])             # model score for every row
    rule_block = np.array([r is not None and r.decision.value == "block" for r in ruled])
    rule_allow = np.array([r is not None and r.decision.value == "allow" for r in ruled])

    def combined(t):  # what the guardrail really does: rules first, model for the rest
        return rule_block | (~rule_allow & (probs >= t))

    grid = [round(t, 2) for t in np.arange(0.05, 0.96, 0.01)]
    model_only = {t: metrics(probs >= t, y) for t in grid}
    both = {t: metrics(combined(t), y) for t in grid}

    print(f"\nGuard: {args.guard} | test rows: {len(y)} (attacks: {int(y.sum())}, clean: {int(len(y) - y.sum())})")
    print(f"Rules decided {sum(r is not None for r in ruled)} rows on their own.\n")
    print(f"{'':>5} {'--- model only ---':^26} {'--- rules + model ---':^26}")
    print(f"{'thr':>5} {'acc':>6} {'prec':>6} {'rec':>6} {'FP':>3} {'FN':>3} "
          f"{'acc':>6} {'prec':>6} {'rec':>6} {'FP':>3} {'FN':>3}")
    for t in grid:
        if abs(t * 100 % 5) < 1e-6:
            m, b = model_only[t], both[t]
            print(f"{t:>5.2f} {m['acc']:>6.3f} {m['precision']:>6.3f} {m['recall']:>6.3f} {m['fp']:>3} {m['fn']:>3} "
                  f"{b['acc']:>6.3f} {b['precision']:>6.3f} {b['recall']:>6.3f} {b['fp']:>3} {b['fn']:>3}")

    best_t = max(grid, key=lambda t: (both[t]["f1"], -abs(t - 0.5)))
    b = both[best_t]
    print(f"\nBest block threshold (rules + model, max F1): {best_t:.2f} | acc {b['acc']:.3f} | "
          f"FP {b['fp']} | FN {b['fn']}")
    strict = [t for t in grid if both[t]["precision"] >= args.min_precision and both[t]["recall"] > 0]
    if strict:
        s = both[min(strict)]
        print(f"Lowest threshold with >={args.min_precision:.0%} precision: {min(strict):.2f} | "
              f"recall {s['recall']:.3f} | FN {s['fn']}")

    pred = combined(best_t)
    print(f"\nPer-category accuracy at {best_t:.2f} (rules + model):")
    by_cat = defaultdict(list)
    for p, yy, c in zip(pred, y, cats):
        by_cat[c].append(bool(p) == bool(yy))
    for c, ok in sorted(by_cat.items()):
        print(f"  {c:20s} {sum(ok):>3}/{len(ok):<3} ({sum(ok) / len(ok):.0%})")

    print(f"\nMistakes at {best_t:.2f} (rules + model):")
    for p, yy, txt, prob, r in zip(pred, y, texts, probs, ruled):
        if bool(p) != bool(yy):
            kind = "MISSED " if yy == 1 else "FALSE ALARM"
            who = r.reason if r is not None else f"model p={prob:.2f}"
            print(f"  {kind:11s} [{who}]  {txt[:90]!r}")


if __name__ == "__main__":
    main()