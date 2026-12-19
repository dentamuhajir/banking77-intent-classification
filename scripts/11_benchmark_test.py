"""Ukur latency satu input SVM dan BERT seed 42 pada 3.080 pertanyaan test di CPU laptop.

Prosedur sama dengan benchmark validasi (Bab 3.4.2). Label hasil pengukuran dicocokkan dengan
prediksi evaluasi test (`10_evaluate_test.py`). Tidak ada pemilihan model di sini.
"""

import argparse
import csv
import hashlib
import json
import os
import platform
import random
import statistics
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

# Tetapkan sebelum impor pustaka yang dapat membuat thread pool.
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS",
               "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
for variable in THREAD_VARS:
    os.environ[variable] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import psutil
import torch
from threadpoolctl import threadpool_info, threadpool_limits

from inference import load_bert_predictor, load_svm_predictor
from svm_common import load_json, read_development_data


ROOT = Path(__file__).resolve().parents[1]
ORDER_SEEDS = (2026, 2027, 2028)
PIPELINES = {"svm": "svm_s42", "bert": "bert_s42"}


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cpu_name():
    if platform.system() == "Windows":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return platform.processor() or platform.machine()


def read_test_references(data_dir, evaluation):
    manifest = load_json(ROOT / "data/raw/manifest.json")
    test_path = data_dir / "raw/test.csv"
    if checksum(test_path) != manifest["files"]["test.csv"]["sha256"]:
        raise ValueError("Checksum test.csv berbeda dari manifes audit")
    with test_path.open(encoding="utf-8", newline="") as stream:
        test = list(csv.DictReader(stream))
    predictions_path = evaluation / "predictions.csv"
    report = load_json(evaluation / "test_report.json")
    if checksum(predictions_path) != report["predictions_sha256"]:
        raise ValueError("predictions.csv berbeda dari test_report.json")
    with predictions_path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if [int(r["test_id"]) for r in rows] != list(range(len(test))) or [r["label"] for r in rows] != [t["category"] for t in test]:
        raise ValueError("ID atau label prediksi test tidak cocok dengan test resmi")
    refs = {name: [r[column] for r in rows] for name, column in PIPELINES.items()}
    return test, refs, report


def run(data_dir, evaluation, output):
    if output.exists():
        raise FileExistsError(f"Hasil sudah ada. Untuk pengukuran baru pilih --output yang berbeda: {output}")
    selection = load_json(ROOT / "artifacts/validation_cpu/model_selection.json")
    test, refs, evaluation_report = read_test_references(data_dir, evaluation)
    artifacts = evaluation_report["artifacts"]
    if artifacts["bert_s42"]["sha256"] != selection["artifact"]["sha256"]:
        raise ValueError("BERT seed 42 pada evaluasi test bukan artefak yang dibekukan.")
    svm_file = ROOT / "artifacts" / artifacts["svm_s42"]["path"]
    ckpt = ROOT / "artifacts" / artifacts["bert_s42"]["path"]
    if checksum(svm_file) != artifacts["svm_s42"]["sha256"] or \
            {f.name: checksum(f) for f in ckpt.iterdir() if f.is_file()} != artifacts["bert_s42"]["sha256"]:
        raise ValueError("Checksum model berbeda dari evaluasi test.")
    development = read_development_data(data_dir)
    labels = development.labels
    texts = [r["text"] for r in test]
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    predictors = {"svm": load_svm_predictor(svm_file),
                  "bert": load_bert_predictor(ckpt, labels, selection["artifact"]["max_length"])}
    output.parent.mkdir(parents=True, exist_ok=True)
    started = datetime.now().astimezone().isoformat()
    with TemporaryDirectory(dir=output.parent) as tmp, threadpool_limits(limits=1):
        stage = Path(tmp) / "result"
        stage.mkdir()
        warm = random.Random(42).sample(development.fit_text, 100)
        for predict in predictors.values():
            for text in warm:
                predict(text)
        pools = threadpool_info()
        if (any(pool["num_threads"] != 1 for pool in pools) or torch.get_num_threads() != 1
                or torch.get_num_interop_threads() != 1 or os.environ["TOKENIZERS_PARALLELISM"] != "false"):
            raise RuntimeError("Konfigurasi single-thread belum efektif.")
        rounds = []
        observations = stage / "observations.csv"
        with observations.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("pipeline", "order_seed", "position", "test_id", "label", "prediction", "latency_ns"))
            for index, seed in enumerate(ORDER_SEEDS):
                order = list(range(len(texts)))
                random.Random(seed).shuffle(order)
                for name in (("svm", "bert") if index % 2 == 0 else ("bert", "svm")):
                    predict = predictors[name]
                    durations = []
                    for position, i in enumerate(order):
                        begin = time.perf_counter_ns()
                        label = predict(texts[i])
                        ns = time.perf_counter_ns() - begin
                        if label != refs[name][i]:
                            raise ValueError(f"Prediksi {name} pada test ID {i} berbeda dari evaluasi test.")
                        durations.append(ns)
                        writer.writerow((name, seed, position, i, test[i]["category"], label, ns))
                    times = np.asarray(durations) / 1e6
                    rounds.append({"pipeline": name, "order_seed": seed, "rows": len(times),
                                   "median_ms": float(np.median(times)), "p95_ms": float(np.percentile(times, 95))})
                    print(f"{name} putaran {seed}: {len(times)} teks, median {rounds[-1]['median_ms']:.3f} ms", flush=True)
        medians = {m: statistics.median(r["median_ms"] for r in rounds if r["pipeline"] == m) for m in PIPELINES}
        environment = {
            "os": platform.platform(), "cpu": cpu_name(), "physical_cores": psutil.cpu_count(logical=False),
            "logical_cpus": os.cpu_count(), "ram_bytes": psutil.virtual_memory().total, "python": platform.python_version(),
            "packages": {p: version(p) for p in ("torch", "transformers", "tokenizers", "safetensors", "numpy",
                          "scipy", "joblib", "scikit-learn", "threadpoolctl", "psutil")},
            "torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
            "tokenizers_parallelism": os.environ["TOKENIZERS_PARALLELISM"],
            "threadpools": [{k: p.get(k) for k in ("internal_api", "prefix", "version", "num_threads")} for p in pools],
        }
        report = {"subset": "test", "rows": len(texts), "data_revision": evaluation_report["data_revision"],
                  "frozen_model_version": selection["model_version"], "model_seed": 42,
                  "test_report_predictions_sha256": evaluation_report["predictions_sha256"],
                  "warmup_per_pipeline": len(warm), "warmup_subset": "fitting", "warmup_seed": 42, "batch_size": 1,
                  "timer": "perf_counter_ns", "started": started, "finished": datetime.now().astimezone().isoformat(),
                  "environment": environment, "rounds": rounds, "median_of_medians_ms": medians,
                  "observations_sha256": checksum(observations),
                  "artifact_bytes": {"svm": svm_file.stat().st_size,
                                     "bert": sum(f.stat().st_size for f in ckpt.iterdir() if f.is_file())}}
        (stage / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
        stage.rename(output)
    print(f"Median dari tiga median: SVM {medians['svm']:.3f} ms, BERT {medians['bert']:.3f} ms. Hasil di {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--evaluation", type=Path, default=ROOT / "artifacts/test_eval")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/test_cpu")
    args = parser.parse_args()
    run(args.data_dir, args.evaluation, args.output)
