"""Uji konsistensi label API dengan prediksi offline pada 100 pertanyaan test (Bab 3.6).

Sampel dengan seed 2026: satu pertanyaan dari setiap 77 intent dan 23 tambahan tanpa pengembalian.
Setiap teks dikirim berurutan ke backend yang sedang berjalan. Waktu respons API (pulang-pergi di
localhost, termasuk validasi, serialisasi, dan penyimpanan riwayat) dicatat terpisah dari latency model.
"""

import argparse
import csv
import json
import random
import statistics
import time
import urllib.request
from datetime import datetime
from pathlib import Path

from svm_common import load_json, sha256


ROOT = Path(__file__).resolve().parents[1]
SEED = 2026
EXTRA = 23


def sample_ids(labels_by_id, labels):
    rng = random.Random(SEED)
    chosen = []
    for label in labels:
        chosen.append(rng.choice([i for i, y in enumerate(labels_by_id) if y == label]))
    rest = sorted(set(range(len(labels_by_id))) - set(chosen))
    return chosen + rng.sample(rest, EXTRA)


def call(base, method, path, body=None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(base + path, data=data, method=method, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def run(base, evaluation, output):
    if output.exists():
        raise FileExistsError(f"Hasil sudah ada. Pilih --output lain: {output}")
    selection = load_json(ROOT / "artifacts/validation_cpu/model_selection.json")
    labels = load_json(ROOT / "data/processed/label_mapping.json")["id_to_label"]
    report = load_json(evaluation / "test_report.json")
    predictions_path = evaluation / "predictions.csv"
    if sha256(predictions_path) != report["predictions_sha256"]:
        raise ValueError("predictions.csv berbeda dari test_report.json")
    column = f"{selection['model']}_s{selection['seed']}"
    with predictions_path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    with (ROOT / "data/raw/test.csv").open(encoding="utf-8", newline="") as stream:
        texts = [r["text"] for r in csv.DictReader(stream)]
    health = call(base, "GET", "/health")
    if health.get("model_version") != selection["model_version"]:
        raise ValueError(f"Backend melayani {health.get('model_version')}, bukan {selection['model_version']}")

    ids = sample_ids([r["label"] for r in rows], labels)
    results = []
    for test_id in ids:
        begin = time.perf_counter_ns()
        response = call(base, "POST", "/api/v1/classify", {"text": texts[test_id]})
        api_ms = (time.perf_counter_ns() - begin) / 1e6
        offline = rows[test_id][column]
        results.append({"test_id": test_id, "label": rows[test_id]["label"], "offline": offline,
                        "api": response["intent"], "match": response["intent"] == offline,
                        "model_version": response["model_version"], "api_response_ms": api_ms,
                        "pipeline_latency_ms": response["pipeline_latency_ms"]})
    matches = sum(r["match"] for r in results)
    api_ms = [r["api_response_ms"] for r in results]
    summary = {
        "base_url": base, "model_version": selection["model_version"], "offline_column": column,
        "sample_seed": SEED, "sample_size": len(ids), "classes_covered": len({rows[i]["label"] for i in ids}),
        "matches": matches, "passed": matches == len(ids),
        "api_response_ms": {"median": statistics.median(api_ms), "p95": float(sorted(api_ms)[int(0.95 * (len(api_ms) - 1))]),
                            "note": "pulang-pergi localhost, berurutan, termasuk validasi, serialisasi, dan SQLite"},
        "pipeline_latency_ms_median": statistics.median(r["pipeline_latency_ms"] for r in results),
        "test_report_predictions_sha256": report["predictions_sha256"],
        "finished": datetime.now().astimezone().isoformat(),
    }
    output.mkdir(parents=True)
    with (output / "parity.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    (output / "parity.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"{matches}/{len(ids)} label API cocok dengan prediksi offline. Median respons API "
          f"{summary['api_response_ms']['median']:.1f} ms. Hasil di {output}", flush=True)
    if not summary["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--evaluation", type=Path, default=ROOT / "artifacts/test_eval")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/api_parity")
    args = parser.parse_args()
    run(args.base_url, args.evaluation, args.output)
