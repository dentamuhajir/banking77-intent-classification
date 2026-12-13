"""Ukur kedua artefak seed 42 pada CPU yang sama lalu bekukan pilihan model."""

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
from decimal import Decimal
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
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_info, threadpool_limits

from inference import load_bert_predictor, load_svm_predictor
from svm_common import load_json, read_development_data


ROOT = Path(__file__).resolve().parents[1]
ORDER_SEEDS = (2026, 2027, 2028)


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def reference_predictions(path, expected_hash, data):
    if checksum(path) != expected_hash:
        raise ValueError(f"Checksum prediksi berbeda: {path}")
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if [int(r["train_row_id"]) for r in rows] != data.val_ids or [r["label"] for r in rows] != data.val_y:
        raise ValueError("ID atau label validasi berbeda dari laporan Colab.")
    return [r["prediction"] for r in rows]


def choose_model(scores, medians):
    gap = abs(Decimal(str(scores["bert"])) - Decimal(str(scores["svm"])))
    if gap > Decimal("0.005"):
        return max(scores, key=scores.get), "validation_macro_f1"
    if medians["bert"] < medians["svm"]:
        return "bert", "validation_median_latency_ms"
    return "svm", "validation_median_latency_ms" if medians["svm"] < medians["bert"] else "exact_tie"


def cpu_name():
    if platform.system() == "Windows":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return platform.processor() or platform.machine()


def run(output):
    if output.exists():
        raise FileExistsError(f"Hasil sudah ada. Untuk pengukuran baru pilih --output yang berbeda: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    results = ROOT / "artifacts/results"
    models = ROOT / "artifacts/models"
    svm = load_json(results / "svm_tuning_colab.json")
    selection = load_json(results / "bert_tuning_seed42.json")["winner"]
    rate = selection["learning_rate"]
    report_path = results / f"bert_seed42_lr{rate:g}_report.json"
    bert = load_json(report_path)
    data = read_development_data(ROOT / "data")
    mapping_hash = checksum(ROOT / "data/processed/label_mapping.json")
    if (checksum(report_path) != selection["report_sha256"] or selection["directory"] != f"models/bert_seed42_lr{rate:g}"
            or data.split_hash != svm["split_sha256"] or data.split_hash != bert["config"]["split_sha256"]
            or mapping_hash != svm["label_mapping_sha256"] or mapping_hash != bert["config"]["label_mapping_sha256"]
            or data.revision != svm["data_revision"] or data.revision != bert["config"]["data_revision"]
            or svm["svm_seed"] != 42 or bert["config"]["seed"] != 42):
        raise ValueError("Identitas artefak, pemetaan label, atau split berbeda dari seleksi.")
    svm_file = models / svm["model_filename"]
    bert_root = ROOT / "artifacts" / selection["directory"]
    ckpt = bert_root / "checkpoint"
    hashes = {f.name: checksum(f) for f in ckpt.iterdir() if f.is_file()}
    expected = {k.removeprefix("checkpoint/"): v for k, v in bert["sha256"].items() if k.startswith("checkpoint/")}
    if hashes != expected or checksum(svm_file) != svm["model_sha256"]:
        raise ValueError("Checksum model berbeda dari laporan Colab.")
    refs = {
        "svm": reference_predictions(results / svm["predictions_filename"], svm["predictions_sha256"], data),
        "bert": reference_predictions(bert_root / "validation_predictions.csv", bert["sha256"]["validation_predictions.csv"], data),
    }
    scores = {m: float(f1_score(data.val_y, pred, labels=data.labels, average="macro", zero_division=0))
              for m, pred in refs.items()}
    if not np.allclose([scores["svm"], scores["bert"]], [svm["winner"]["validation_macro_f1"],
                       selection["validation_macro_f1"]], rtol=0, atol=1e-15):
        raise ValueError("Macro-F1 per ID berbeda dari laporan seleksi.")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    predictors = {"svm": load_svm_predictor(svm_file), "bert": load_bert_predictor(ckpt, data.labels, bert["config"]["max_length"])}
    started = datetime.now().astimezone().isoformat()
    with TemporaryDirectory(dir=output.parent) as tmp, threadpool_limits(limits=1):
        stage = Path(tmp) / "result"
        stage.mkdir()
        warm = random.Random(42).sample(data.fit_text, 100)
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
            writer.writerow(("pipeline", "order_seed", "position", "train_row_id", "label", "prediction", "latency_ns"))
            for index, seed in enumerate(ORDER_SEEDS):
                order = list(range(len(data.val_ids)))
                random.Random(seed).shuffle(order)
                for name in (("svm", "bert") if index % 2 == 0 else ("bert", "svm")):
                    predict = predictors[name]
                    durations = []
                    for position, i in enumerate(order):
                        text = data.val_text[i]
                        begin = time.perf_counter_ns()
                        label = predict(text)
                        ns = time.perf_counter_ns() - begin
                        if label != refs[name][i]:
                            raise ValueError(f"Prediksi {name} pada ID {data.val_ids[i]} berbeda dari Colab.")
                        durations.append(ns)
                        writer.writerow((name, seed, position, data.val_ids[i], data.val_y[i], label, ns))
                    times = np.asarray(durations) / 1e6
                    rounds.append({"pipeline": name, "order_seed": seed, "rows": len(times),
                                   "median_ms": float(np.median(times)), "p95_ms": float(np.percentile(times, 95))})
                    print(f"{name} putaran {seed}: {len(times)} teks, median {rounds[-1]['median_ms']:.3f} ms", flush=True)
        medians = {m: statistics.median(r["median_ms"] for r in rounds if r["pipeline"] == m) for m in refs}
        selected, reason = choose_model(scores, medians)
        identities = {
            "svm": {"path": f"models/{svm_file.name}", "sha256": svm["model_sha256"], "bytes": svm_file.stat().st_size},
            "bert": {"path": selection["directory"] + "/checkpoint", "sha256": hashes,
                     "bytes": sum((ckpt / name).stat().st_size for name in hashes), "epoch": selection["best_epoch"],
                     "learning_rate": rate, "max_length": bert["config"]["max_length"]},
        }
        environment = {
            "os": platform.platform(), "cpu": cpu_name(), "physical_cores": psutil.cpu_count(logical=False),
            "logical_cpus": os.cpu_count(), "ram_bytes": psutil.virtual_memory().total, "python": platform.python_version(),
            "packages": {p: version(p) for p in ("torch", "transformers", "tokenizers", "safetensors", "numpy",
                          "scipy", "joblib", "scikit-learn", "threadpoolctl", "psutil")},
            "torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
            "tokenizers_parallelism": os.environ["TOKENIZERS_PARALLELISM"],
            "threadpools": [{k: p.get(k) for k in ("internal_api", "prefix", "version", "num_threads")} for p in pools],
        }
        report = {"subset": "validation", "split_sha256": data.split_hash, "data_revision": data.revision,
                  "label_mapping_sha256": mapping_hash, "model_seed": 42, "warmup_per_pipeline": len(warm),
                  "warmup_subset": "fitting", "warmup_seed": 42, "batch_size": 1, "timer": "perf_counter_ns",
                  "started": started, "finished": datetime.now().astimezone().isoformat(), "environment": environment,
                  "rounds": rounds, "median_of_medians_ms": medians, "observations_sha256": checksum(observations),
                  "validation_macro_f1": scores, "artifacts": identities}
        report_path = stage / "benchmark.json"
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
        model_hash = hashes["model.safetensors"] if selected == "bert" else svm["model_sha256"]
        decision = {"model": selected, "model_version": f"{selected}-s42-{model_hash[:12]}", "seed": 42,
                    "artifact": identities[selected], "source_root": "Skripsi Banking77", "split": "validation",
                    "data_revision": data.revision, "label_mapping_sha256": mapping_hash,
                    "split_sha256": data.split_hash, "validation_macro_f1": scores, "absolute_tolerance": 0.005,
                    "delta_bert_minus_svm": scores["bert"] - scores["svm"], "median_latency_ms": medians,
                    "selection_criterion": reason, "benchmark_sha256": checksum(report_path), "frozen_at": report["finished"]}
        (stage / "model_selection.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8", newline="\n")
        stage.rename(output)
        print(f"Model terpilih {decision['model_version']}. Hasil tersimpan di {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/validation_cpu")
    run(parser.parse_args().output)
