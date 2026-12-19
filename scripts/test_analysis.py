"""Metrik, bootstrap berpasangan, dan pasangan intent tertukar untuk evaluasi test."""

import statistics
from collections import Counter

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support


def metrics(y_true, y_pred, labels):
    p, r, f, support = precision_recall_fscore_support(y_true, y_pred, labels=labels, average=None, zero_division=0)
    macro = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    return {
        "rows": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(macro[0]), "macro_recall": float(macro[1]), "macro_f1": float(macro[2]),
        "per_class": [{"label": label, "precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                       "support": int(support[i])} for i, label in enumerate(labels)],
    }


def _macro_f1_from_codes(true_codes, pred_codes, k):
    # Sama dengan sklearn f1_score(average="macro", zero_division=0) untuk label 0..k-1.
    tp = np.bincount(true_codes[true_codes == pred_codes], minlength=k)
    true_count = np.bincount(true_codes, minlength=k)
    pred_count = np.bincount(pred_codes, minlength=k)
    denominator = true_count + pred_count
    f1 = np.divide(2 * tp, denominator, out=np.zeros(k), where=denominator > 0)
    return float(f1.mean())


def paired_bootstrap(y_true, pred_a, pred_b, labels, replicates=2000, seed=2026):
    """Interval persentil 95% untuk macro-F1(b) - macro-F1(a), resampling di dalam setiap kelas."""
    code = {label: i for i, label in enumerate(labels)}
    true = np.array([code[y] for y in y_true])
    a = np.array([code[y] for y in pred_a])
    b = np.array([code[y] for y in pred_b])
    k = len(labels)
    rng = np.random.default_rng(seed)
    by_class = [np.flatnonzero(true == c) for c in range(k)]
    deltas = np.empty(replicates)
    for n in range(replicates):
        idx = np.concatenate([rng.choice(rows, size=len(rows), replace=True) for rows in by_class if len(rows)])
        deltas[n] = _macro_f1_from_codes(true[idx], b[idx], k) - _macro_f1_from_codes(true[idx], a[idx], k)
    observed = _macro_f1_from_codes(true, b, k) - _macro_f1_from_codes(true, a, k)
    low, high = np.percentile(deltas, [2.5, 97.5])
    return {"replicates": replicates, "seed": seed, "stratified_by_class": True,
            "observed_delta": observed, "ci95_low": float(low), "ci95_high": float(high),
            "share_positive": float((deltas > 0).mean())}


def confused_pairs(ids, texts, y_true, y_pred, top=10, examples=3):
    """Pasangan tak berurutan dengan jumlah kesalahan dua arah terbanyak, plus rincian tiap arah."""
    directed = Counter((t, p) for t, p in zip(y_true, y_pred) if t != p)
    totals = Counter()
    for (t, p), n in directed.items():
        totals[tuple(sorted((t, p)))] += n
    ranked = sorted(totals.items(), key=lambda item: (-item[1], item[0]))[:top]
    rows = []
    for (a, b), total in ranked:
        entry = {"intent_a": a, "intent_b": b, "total": total, "a_to_b": directed[(a, b)], "b_to_a": directed[(b, a)],
                 "examples": []}
        for t, p in ((a, b), (b, a)):
            found = [(i, x) for i, x, yt, yp in zip(ids, texts, y_true, y_pred) if yt == t and yp == p][:examples]
            entry["examples"] += [{"test_id": i, "reference": t, "prediction": p, "text": x} for i, x in found]
        rows.append(entry)
    return rows


def confusion(y_true, y_pred, labels):
    return confusion_matrix(y_true, y_pred, labels=labels)


def seed_summary(scores):
    values = list(scores.values())
    return {"per_seed": scores, "mean": statistics.mean(values),
            "sample_sd": statistics.stdev(values) if len(values) > 1 else 0.0}
