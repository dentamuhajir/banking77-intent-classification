"""Seleksi learning rate BERT pada fitting dan validasi Banking77, seed 42."""

import argparse
import csv
import hashlib
import json
import math
import platform
import statistics
import time
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, set_seed

from svm_common import load_json, read_development_data, sha256


MODEL = "google-bert/bert-base-uncased"
REVISION = "86b5e0934494bd15c9632b12f734a8a67f723594"
RATES = (2e-5, 5e-5)
SEED = 42
BATCH_SIZE = 16
MAX_LENGTH = 128
EPOCHS = 5
PATIENCE = 2


def encode_split(texts, labels, label_to_id, tokenizer):
    # Ukur panjang dengan token khusus sebelum memotong dari kanan.
    lengths = tokenizer(texts, truncation=False, return_length=True, verbose=False)["length"]
    truncated = sum(length > MAX_LENGTH for length in lengths)
    encoded = tokenizer(texts, truncation=True, max_length=MAX_LENGTH)
    samples = [
        {**{key: values[i] for key, values in encoded.items()}, "labels": label_to_id[label]}
        for i, label in enumerate(labels)
    ]
    return samples, {"rows": len(texts), "truncated": truncated, "fraction": truncated / len(texts)}


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    predictions = []
    for batch in loader:
        inputs = {key: value.to(device) for key, value in batch.items() if key != "labels"}
        logits = model(**inputs).logits
        if not torch.isfinite(logits).all().item():
            raise ValueError("Logit validasi tidak berhingga.")
        predictions.extend(logits.argmax(dim=1).tolist())
    return predictions


def file_hashes(folder):
    hashes = {}
    for file in sorted(folder.rglob("*")):
        if file.is_file() and file != folder / "report.json":
            with file.open("rb") as stream:
                hashes[file.relative_to(folder).as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
    return hashes


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def best_epoch(history):
    # max mempertahankan entri pertama jika skor persis sama.
    return max(history, key=lambda row: row["validation_macro_f1"])


def train_candidate(stage, rate, data, train_samples, valid_samples, tokenizer, device, seed=SEED):
    set_seed(seed)
    collate = DataCollatorWithPadding(tokenizer)
    generator = torch.Generator().manual_seed(seed)
    training = DataLoader(train_samples, batch_size=BATCH_SIZE, collate_fn=collate, shuffle=True, generator=generator)
    validation = DataLoader(valid_samples, batch_size=BATCH_SIZE, collate_fn=collate, shuffle=False)
    label_to_id = {label: i for i, label in enumerate(data.labels)}
    id_to_label = dict(enumerate(data.labels))
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, revision=REVISION, use_safetensors=True, num_labels=len(data.labels),
        label2id=label_to_id, id2label=id_to_label,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=0.01)
    expected = [label_to_id[label] for label in data.val_y]
    history = []
    checkpoint = stage / "checkpoint"
    tokenizer.save_pretrained(checkpoint)
    for epoch in range(1, EPOCHS + 1):
        started = time.monotonic()
        model.train()
        total_loss = 0.0
        for step, batch in enumerate(training, start=1):
            optimizer.zero_grad(set_to_none=True)
            batch = {key: value.to(device) for key, value in batch.items()}
            loss = model(**batch).loss
            loss_value = loss.item()
            if not math.isfinite(loss_value):
                raise ValueError(f"Loss tidak berhingga pada epoch {epoch}.")
            loss.backward()
            optimizer.step()
            total_loss += loss_value * len(batch["labels"])
            if step % 100 == 0:
                print(f"LR {rate:g} | epoch {epoch} | batch {step}/{len(training)}", flush=True)
        predicted = evaluate(model, validation, device)
        score = float(f1_score(expected, predicted, labels=list(id_to_label), average="macro", zero_division=0))
        history.append({
            "epoch": epoch, "training_loss": total_loss / len(train_samples),
            "validation_macro_f1": score, "train_validation_seconds": time.monotonic() - started,
        })
        best = best_epoch(history)
        print(f"Seed {seed} | LR {rate:g} | epoch {epoch}/{EPOCHS} | macro-F1 validasi {score:.6f}", flush=True)
        if epoch == best["epoch"]:
            model.save_pretrained(checkpoint, safe_serialization=True)
            best_predictions = predicted
        elif epoch - best["epoch"] >= PATIENCE:
            break

    del optimizer, model
    restored_tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    restored = AutoModelForSequenceClassification.from_pretrained(checkpoint, local_files_only=True).to(device)
    if restored.config.id2label != id_to_label or restored.config.label2id != label_to_id:
        raise ValueError("Pemetaan checkpoint berbeda dari pemetaan data.")
    restored_samples, _ = encode_split(data.val_text, data.val_y, label_to_id, restored_tokenizer)
    reloaded = evaluate(restored, DataLoader(restored_samples, batch_size=BATCH_SIZE,
                                            collate_fn=DataCollatorWithPadding(restored_tokenizer)), device)
    if reloaded != best_predictions:
        raise ValueError("Prediksi checkpoint terbaik berubah setelah dimuat ulang.")
    with (stage / "validation_predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("train_row_id", "label", "prediction"))
        writer.writerows((i, label, id_to_label[p]) for i, label, p in zip(data.val_ids, data.val_y, reloaded))
    return {"history": history, "best_epoch": best["epoch"], "validation_macro_f1": best["validation_macro_f1"],
            "reload_matches": len(reloaded)}


def seed42_winner(project, protocol):
    selection = load_json(project / "results/bert_tuning_seed42.json")
    runs = selection["runs"]
    if (selection["config"] != protocol or len(runs) != len(RATES)
            or {r["learning_rate"] for r in runs} != set(RATES)):
        raise ValueError("Protokol atau kandidat seed 42 berbeda dari hasil seleksi.")
    winner = max(runs, key=lambda r: (r["validation_macro_f1"], -r["learning_rate"]))
    rate = winner["learning_rate"]
    folder = project / "models" / f"bert_seed42_lr{rate:g}"
    if (winner != selection["winner"] or winner["directory"] != folder.relative_to(project).as_posix()
            or sha256(folder / "report.json") != winner["report_sha256"]):
        raise ValueError("Identitas run pemenang seed 42 tidak cocok.")
    report = load_json(folder / "report.json")
    if (report["config"] != {**protocol, "learning_rate": rate} or file_hashes(folder) != report["sha256"]
            or any(report[k] != winner[k] for k in ("best_epoch", "validation_macro_f1", "reload_matches"))):
        raise ValueError("Artefak pemenang seed 42 berbeda dari laporan.")
    return winner


def tune(project, device, repeat_seeds=False):
    data = read_development_data(project / "data")
    mapping_path = project / "data/processed/label_mapping.json"
    mapping = load_json(mapping_path)
    reference = load_json(project / "results/svm_tuning_colab.json")
    if (data.revision != reference["data_revision"] or data.split_hash != reference["split_sha256"]
            or sha256(mapping_path) != reference["label_mapping_sha256"] or data.split_seed != SEED
            or len(data.labels) != 77 or data.labels != load_json(project / "data/raw/categories.json")
            or mapping["label_to_id"] != {label: i for i, label in enumerate(data.labels)}):
        raise ValueError("Revisi data, split, atau pemetaan label berbeda dari protokol SVM.")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, truncation_side="right")
    train_samples, fit_stats = encode_split(data.fit_text, data.fit_y, mapping["label_to_id"], tokenizer)
    valid_samples, val_stats = encode_split(data.val_text, data.val_y, mapping["label_to_id"], tokenizer)
    protocol = {
        "model": MODEL, "revision": REVISION, "seed": SEED, "split_seed": data.split_seed,
        "split_sha256": data.split_hash, "label_mapping_sha256": sha256(mapping_path), "data_revision": data.revision,
        "max_length": MAX_LENGTH, "batch_size": BATCH_SIZE, "max_epochs": EPOCHS, "patience": PATIENCE,
        "optimizer": "AdamW", "weight_decay": 0.01, "lr_schedule": "constant",
        "truncation": {"fitting": fit_stats, "validation": val_stats},
    }
    models = project / "models"
    models.mkdir(exist_ok=True, parents=True)
    runs = []
    if repeat_seeds:
        reference_run = seed42_winner(project, protocol)
        runs.append({**reference_run, "seed": SEED})
        candidates = [(s, reference_run["learning_rate"]) for s in (13, 2026)]
    else:
        candidates = [(SEED, rate) for rate in RATES]
    for seed, rate in candidates:
        config = {**protocol, "seed": seed, "learning_rate": rate}
        folder = models / f"bert_seed{seed}_lr{rate:g}"
        print(f"Seed {seed} | LR {rate:g}", flush=True)
        if folder.exists():
            report = load_json(folder / "report.json")
            if report["config"] != config or file_hashes(folder) != report["sha256"]:
                raise ValueError(f"Konfigurasi atau checksum run tersimpan berbeda: {folder}")
            print(f"Memakai kembali run terverifikasi {folder.name}", flush=True)
        else:
            with TemporaryDirectory(dir=models) as tmp:
                stage = Path(tmp) / "candidate"
                stage.mkdir()
                report = train_candidate(stage, rate, data, train_samples, valid_samples, tokenizer, device, seed=seed)
                report.update({
                    "config": config, "sha256": file_hashes(stage), "python": platform.python_version(),
                    "device": torch.cuda.get_device_name(device) if device.type == "cuda" else device.type,
                    "cuda": torch.version.cuda, "packages": {k: version(k) for k in
                        ("torch", "transformers", "tokenizers", "scikit-learn", "safetensors")},
                })
                write_json(stage / "report.json", report)
                stage.rename(folder)
        runs.append({"learning_rate": rate, "best_epoch": report["best_epoch"],
                     "validation_macro_f1": report["validation_macro_f1"], "reload_matches": report["reload_matches"],
                     "directory": folder.relative_to(project).as_posix(), "report_sha256": sha256(folder / "report.json")})
        if repeat_seeds:
            runs[-1]["seed"] = seed
    results = project / "results"
    if repeat_seeds:
        scores = [r["validation_macro_f1"] for r in runs]
        payload = {"learning_rate": reference_run["learning_rate"], "split_sha256": data.split_hash,
                   "seed42_selection_sha256": sha256(results / "bert_tuning_seed42.json"),
                   "runs": runs, "mean_validation_macro_f1": statistics.mean(scores),
                   "sample_sd_validation_macro_f1": statistics.stdev(scores)}
        filename = "bert_seeds_validation.json"
        message = f"Pengulangan BERT selesai. Macro-F1 validasi rata-rata {statistics.mean(scores):.6f} (3 seed)."
    else:
        winner = max(runs, key=lambda r: (r["validation_macro_f1"], -r["learning_rate"]))
        payload = {"config": protocol, "runs": runs, "winner": winner}
        filename = "bert_tuning_seed42.json"
        message = (f"Tuning BERT selesai. LR {winner['learning_rate']:g}, epoch {winner['best_epoch']}, "
                   f"macro-F1 validasi {winner['validation_macro_f1']:.6f}, "
                   f"prediksi cocok {winner['reload_matches']}/{len(data.val_ids)}.")
    with TemporaryDirectory(dir=results) as tmp:
        summary = Path(tmp) / filename
        write_json(summary, payload)
        summary.replace(results / summary.name)
    print(message, flush=True)
    return runs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--repeat-seeds", action="store_true", help="Gunakan LR pemenang untuk seed 13 dan 2026.")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("Aktifkan GPU di Colab lalu jalankan semua sel.")
    tune(args.project, torch.device("cuda"), repeat_seeds=args.repeat_seeds)
