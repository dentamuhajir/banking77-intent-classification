"""Audit kemiripan leksikal train–test (Jaccard token) dan tetapkan subset sensitivitas test.

Dijalankan sebelum evaluasi test agar daftar ID pengecualian sudah tetap sebelum skor test dilihat.
"""

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from svm_common import load_json, sha256


ROOT = Path(__file__).resolve().parents[1]
THRESHOLD = 0.90
TOKEN = re.compile(r"\w+")


def normalize(text):
    return " ".join(text.split())


def tokens(text):
    # Spasi diseragamkan, huruf kecil dengan casefold, lalu deret alfanumerik/garis bawah sebagai himpunan.
    return frozenset(TOKEN.findall(normalize(text).casefold()))


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def near_duplicate_pairs(train, test, threshold=THRESHOLD):
    train_sets = [tokens(r["text"]) for r in train]
    index = defaultdict(set)
    for i, words in enumerate(train_sets):
        for word in words:
            index[word].add(i)
    pairs = []
    for j, row in enumerate(test):
        words = tokens(row["text"])
        candidates = set().union(*(index[w] for w in words)) if words else set()
        for i in sorted(candidates):
            other = train_sets[i]
            score = len(other & words) / len(other | words)
            if score >= threshold and normalize(train[i]["text"]) != normalize(row["text"]):
                pairs.append({"train_id": i, "test_id": j, "jaccard": score,
                              "train_label": train[i]["category"], "test_label": row["category"],
                              "label_differs": train[i]["category"] != row["category"],
                              "train_text": train[i]["text"], "test_text": row["text"]})
    return pairs


def subset_summary(test, excluded, labels):
    kept = [r for j, r in enumerate(test) if j not in excluded]
    counts = Counter(r["category"] for r in kept)
    return {"excluded_test_ids": sorted(excluded), "rows": len(kept),
            "classes_present": sum(counts[label] > 0 for label in labels),
            "min_per_class": min(counts[label] for label in labels),
            "max_per_class": max(counts[label] for label in labels)}


def run(data_dir, output):
    manifest = load_json(ROOT / "data/raw/manifest.json")
    raw = data_dir / "raw"
    for name in ("train.csv", "test.csv"):
        if sha256(raw / name) != manifest["files"][name]["sha256"]:
            raise ValueError(f"Checksum {name} berbeda dari manifes audit")
    train, test = read_rows(raw / "train.csv"), read_rows(raw / "test.csv")
    labels = load_json(ROOT / "data/processed/label_mapping.json")["id_to_label"]
    audit = load_json(ROOT / "data/processed/audit_report.json")
    exact = {j for group in audit["train_test_overlap_groups"] for j in group["test_ids"]}
    pairs = near_duplicate_pairs(train, test)
    near = {p["test_id"] for p in pairs}
    report = {
        "data_revision": manifest["revision"],
        "method": {"normalization": "trim dan penyeragaman spasi, lalu casefold",
                   "tokens": "regex \\w+ sebagai himpunan", "similarity": "Jaccard",
                   "threshold": THRESHOLD, "excludes_identical_after_space_normalization": True},
        "pairs": len(pairs),
        "unique_test_rows": len(near),
        "unique_train_rows": len({p["train_id"] for p in pairs}),
        "pairs_with_label_difference": sum(p["label_differs"] for p in pairs),
        "exact_overlap_test_rows": len(exact),
        "subsets": {
            "official": subset_summary(test, set(), labels),
            "without_exact": subset_summary(test, exact, labels),
            "without_exact_or_near": subset_summary(test, exact | near, labels),
        },
        "pair_list": pairs,
    }
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(pairs)} pasangan, {len(near)} baris test unik, {report['pairs_with_label_difference']} beda label. "
          f"Subset tanpa identik: {report['subsets']['without_exact']['rows']} baris; "
          f"tanpa identik/hampir identik: {report['subsets']['without_exact_or_near']['rows']} baris.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/near_duplicate_report.json")
    args = parser.parse_args()
    run(args.data_dir, args.output)
