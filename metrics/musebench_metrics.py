"""MuseBench metrics computation.

Computes all paper metrics from prediction files (predictions.jsonl):
  - Overall ACC: micro-averaged exact match
  - Single-select CAA: Chance-Adjusted Accuracy per category
  - Multi-select EM: Exact set match per category
  - Multi-select P / R / F1: per-item precision, recall, F1

Usage:
    python -m musebench.metrics.musebench_metrics \
        --benchmark benchmark.json \
        --predictions predictions.jsonl \
        [--output metrics.json]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


def compute_caa(accuracy: float, num_options: int) -> float:
    """Chance-Adjusted Accuracy: (acc - 1/K) / (1 - 1/K)."""
    if num_options <= 1:
        return accuracy
    chance = 1.0 / num_options
    denom = 1.0 - chance
    if denom == 0:
        return 0.0
    return (accuracy - chance) / denom


def compute_prf1(predicted: set[str], correct: set[str]) -> tuple[float, float, float]:
    """Precision, recall, F1 for a single multi-select question."""
    if not predicted and not correct:
        return 1.0, 1.0, 1.0
    if not predicted or not correct:
        return 0.0, 0.0, 0.0
    tp = len(predicted & correct)
    precision = tp / len(predicted)
    recall = tp / len(correct)
    if precision + recall == 0:
        return 0.0, 0.0, 0.0
    f1 = 2 * precision * recall / (precision + recall)
    return precision, recall, f1


def extract_letters(text: str) -> list[str]:
    """Extract answer letters (A-H) from model output."""
    return re.findall(r'\b([A-H])\b', text.upper())


def load_benchmark(path: str | Path) -> dict[str, dict]:
    """Load benchmark JSON, keyed by item id."""
    with open(path) as f:
        items = json.load(f)
    by_id = {}
    for item in items:
        item_id = str(item.get('id', item.get('item_id', '')))
        by_id[item_id] = item
    return by_id


def load_predictions(path: str | Path) -> dict[str, str]:
    """Load predictions.jsonl, return {item_id: raw_prediction}."""
    preds = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            item_id = str(rec.get('id', rec.get('item_id', '')))
            preds[item_id] = rec.get('prediction', rec.get('response', ''))
    return preds


def evaluate(
    benchmark: dict[str, dict],
    predictions: dict[str, str],
) -> dict[str, Any]:
    """Compute all MuseBench metrics.

    Returns a dict with overall and per-category metrics.
    """
    details = []

    for item_id, item in benchmark.items():
        pred_raw = predictions.get(item_id)
        if pred_raw is None:
            continue

        qtype = item.get('question_type', 'single_select')
        gold = item.get('gold_answer', item.get('answer', ''))
        options = item.get('options', item.get('choices', []))
        num_options = len(options)
        category = item.get('top_level_category', 'unknown')

        if isinstance(gold, list):
            gold_set = set(gold)
        else:
            gold_set = set(gold.replace(',', ' ').split())

        pred_letters = set(extract_letters(str(pred_raw)))

        is_correct = pred_letters == gold_set
        em = 1.0 if is_correct else 0.0

        if qtype == 'multi_select':
            p, r, f1 = compute_prf1(pred_letters, gold_set)
        else:
            p, r, f1 = (0.0, 0.0, 0.0)

        details.append({
            'item_id': item_id,
            'category': category,
            'question_type': qtype,
            'num_options': num_options,
            'is_correct': is_correct,
            'em': em,
            'precision': p,
            'recall': r,
            'f1': f1,
        })

    return aggregate_metrics(details)


def aggregate_metrics(details: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-item details into paper metrics."""
    single_items = [d for d in details if d['question_type'] == 'single_select']
    multi_items = [d for d in details if d['question_type'] == 'multi_select']

    # Overall ACC
    total = len(details)
    correct = sum(1 for d in details if d['is_correct'])
    overall_acc = correct / total if total else 0.0

    # Overall single-select CAA
    overall_single_caa = _weighted_caa(single_items)

    # Overall multi-select EM
    overall_multi_em = (
        sum(d['em'] for d in multi_items) / len(multi_items)
        if multi_items else 0.0
    )

    # Overall multi-select P / R / F1
    overall_multi_p = (
        sum(d['precision'] for d in multi_items) / len(multi_items)
        if multi_items else 0.0
    )
    overall_multi_r = (
        sum(d['recall'] for d in multi_items) / len(multi_items)
        if multi_items else 0.0
    )
    overall_multi_f1 = (
        sum(d['f1'] for d in multi_items) / len(multi_items)
        if multi_items else 0.0
    )

    # Per-category
    cats = sorted(set(d['category'] for d in details))
    by_category = {}
    for cat in cats:
        cat_single = [d for d in single_items if d['category'] == cat]
        cat_multi = [d for d in multi_items if d['category'] == cat]
        cat_all = [d for d in details if d['category'] == cat]

        cat_acc = (
            sum(1 for d in cat_all if d['is_correct']) / len(cat_all)
            if cat_all else 0.0
        )

        by_category[cat] = {
            'acc': round(cat_acc * 100, 2),
            'single_caa': round(_weighted_caa(cat_single) * 100, 2),
            'multi_em': round(
                (sum(d['em'] for d in cat_multi) / len(cat_multi) * 100)
                if cat_multi else 0.0, 2
            ),
            'multi_p': round(
                (sum(d['precision'] for d in cat_multi) / len(cat_multi) * 100)
                if cat_multi else 0.0, 2
            ),
            'multi_r': round(
                (sum(d['recall'] for d in cat_multi) / len(cat_multi) * 100)
                if cat_multi else 0.0, 2
            ),
            'multi_f1': round(
                (sum(d['f1'] for d in cat_multi) / len(cat_multi) * 100)
                if cat_multi else 0.0, 2
            ),
            'count': len(cat_all),
        }

    return {
        'overall_acc': round(overall_acc * 100, 2),
        'overall_single_caa': round(overall_single_caa * 100, 2),
        'overall_multi_em': round(overall_multi_em * 100, 2),
        'overall_multi_p': round(overall_multi_p * 100, 2),
        'overall_multi_r': round(overall_multi_r * 100, 2),
        'overall_multi_f1': round(overall_multi_f1 * 100, 2),
        'total': len(details),
        'single_count': len(single_items),
        'multi_count': len(multi_items),
        'by_category': by_category,
    }


def _weighted_caa(items: list[dict]) -> float:
    """CAA weighted by option-count groups."""
    if not items:
        return 0.0
    groups: dict[int, list] = defaultdict(list)
    for d in items:
        groups[d['num_options']].append(d)
    total_w, total_n = 0.0, 0
    for k, grp in groups.items():
        acc = sum(1 for d in grp if d['is_correct']) / len(grp)
        total_w += compute_caa(acc, k) * len(grp)
        total_n += len(grp)
    return total_w / total_n if total_n else 0.0


def main():
    parser = argparse.ArgumentParser(description='Compute MuseBench metrics')
    parser.add_argument('--benchmark', required=True, help='Path to benchmark.json')
    parser.add_argument('--predictions', required=True, help='Path to predictions.jsonl')
    parser.add_argument('--output', default=None, help='Output JSON path (default: stdout)')
    args = parser.parse_args()

    bench = load_benchmark(args.benchmark)
    preds = load_predictions(args.predictions)
    results = evaluate(bench, preds)

    output = json.dumps(results, indent=2, ensure_ascii=False)
    if args.output:
        Path(args.output).write_text(output)
        print(f'Metrics saved to {args.output}')
    else:
        print(output)


if __name__ == '__main__':
    main()
