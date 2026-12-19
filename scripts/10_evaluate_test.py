"""Evaluasi akhir SVM seed 42 dan BERT tiga seed pada 3.080 pertanyaan test resmi.

Skrip hanya berjalan setelah keputusan model dibekukan (model_selection.json) dan subset
sensitivitas ditetapkan (near_duplicate_report.json).
"""

import argparse
import csv
import json
import platform
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

from svm_common import load_json, sha256
from test_analysis import confused_pairs, confusion, metrics, paired_bootstrap, seed_summary


ROOT = Path(__file__).resolve().parents[1]
BERT_SEEDS = (42, 13, 2026)
SUBSETS = ("official", "without_exact", "without_exact_or_near")


def read_test(data_dir, labels):
    manifest = load_json(ROOT / "data/raw/manifest.json")
    path = data_dir / "raw/test.csv"
    if sha256(path) != manifest["files"]["test.csv"]["sha256"]:
        raise ValueError("Checksum test.csv berbeda dari manifes audit")
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 3080 or {r["category"] for r in rows} != set(labels):
        raise ValueError("Test resmi harus berisi 3.080 baris dan 77 label")
    return rows, manifest["revision"]


def verify_checkpoint(folder, report):
    expected = {k.removeprefix("checkpoint/"): v for k, v in report["sha256"].items() if k.startswith("checkpoint/")}
    actual = {f.name: sha256(f) for f in (folder / "checkpoint").iterdir() if f.is_file()}
    if actual != expected:
        raise ValueError(f"Checksum checkpoint berbeda dari laporan: {folder}")
    return actual


@torch.inference_mode()
def predict_bert(folder, texts, labels, max_length, batch_size):
    ckpt = folder / "checkpoint"
    tokenizer = AutoTokenizer.from_pretrained(ckpt, local_files_only=True, truncation_side="right")
    model = AutoModelForSequenceClassification.from_pretrained(ckpt, local_files_only=True, use_safetensors=True).eval()
    if model.config.id2label != dict(enumerate(labels)):
        raise ValueError("Pemetaan kelas BERT berbeda dari 77 intent resmi.")
    lengths = tokenizer(texts, truncation=False, return_length=True, verbose=False)["length"]
    encoded = tokenizer(texts, truncation=True, max_length=max_length)
    samples = [{key: values[i] for key, values in encoded.items()} for i in range(len(texts))]
    loader = DataLoader(samples, batch_size=batch_size, shuffle=False, collate_fn=DataCollatorWithPadding(tokenizer))
    predictions = []
    for batch in loader:
        logits = model(**batch).logits
        if not torch.isfinite(logits).all().item():
            raise ValueError("Logit test tidak berhingga.")
        predictions += [model.config.id2label[int(i)] for i in logits.argmax(dim=1)]
    return predictions, sum(n > max_length for n in lengths)


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def run(data_dir, output, batch_size):
    if output.exists():
        raise FileExistsError(f"Hasil sudah ada. Pilih --output lain untuk evaluasi ulang: {output}")
    results, models = ROOT / "artifacts/results", ROOT / "artifacts/models"
    selection = load_json(ROOT / "artifacts/validation_cpu/model_selection.json")
    near = load_json(ROOT / "data/processed/near_duplicate_report.json")
    labels = load_json(ROOT / "data/processed/label_mapping.json")["id_to_label"]
    if sha256(ROOT / "data/processed/label_mapping.json") != selection["label_mapping_sha256"]:
        raise ValueError("Pemetaan label berbeda dari keputusan yang dibekukan.")
    test, revision = read_test(data_dir, labels)
    if revision != selection["data_revision"] or revision != near["data_revision"]:
        raise ValueError("Revisi data berbeda dari keputusan atau audit kemiripan.")
    ids = list(range(len(test)))
    texts = [r["text"] for r in test]
    y = [r["category"] for r in test]

    svm = load_json(results / "svm_tuning_colab.json")
    svm_file = models / svm["model_filename"]
    if sha256(svm_file) != svm["model_sha256"]:
        raise ValueError("Checksum pipeline SVM berbeda dari laporan Colab.")
    predictions = {"svm_s42": [str(p) for p in joblib.load(svm_file).predict(texts)]}
    identities = {"svm_s42": {"path": f"models/{svm_file.name}", "sha256": svm["model_sha256"]}}

    seeds = load_json(results / "bert_seeds_validation.json")
    truncated = {}
    for run_info in sorted(seeds["runs"], key=lambda r: BERT_SEEDS.index(r["seed"])):
        report_path = results / f"bert_seed{run_info['seed']}_lr{run_info['learning_rate']:g}_report.json"
        if sha256(report_path) != run_info["report_sha256"]:
            raise ValueError(f"Checksum laporan berbeda: {report_path}")
        report = load_json(report_path)
        folder = ROOT / "artifacts" / run_info["directory"]
        hashes = verify_checkpoint(folder, report)
        name = f"bert_s{run_info['seed']}"
        predictions[name], truncated[name] = predict_bert(folder, texts, labels, report["config"]["max_length"], batch_size)
        identities[name] = {"path": run_info["directory"] + "/checkpoint", "sha256": hashes,
                            "epoch": run_info["best_epoch"], "learning_rate": run_info["learning_rate"]}
        print(f"{name}: {len(predictions[name])} prediksi test", flush=True)
    if identities["bert_s42"]["sha256"] != selection["artifact"]["sha256"]:
        raise ValueError("BERT seed 42 bukan artefak yang dibekukan untuk prototipe.")

    keep = {name: [j not in set(spec["excluded_test_ids"]) for j in ids]
            for name, spec in near["subsets"].items()}
    scores = {}
    for subset in SUBSETS:
        mask = keep[subset]
        yt = [v for v, m in zip(y, mask) if m]
        scores[subset] = {}
        for model, pred in predictions.items():
            result = metrics(yt, [v for v, m in zip(pred, mask) if m], labels)
            if subset != "official":
                result.pop("per_class")
            scores[subset][model] = result
    official = scores["official"]
    boot = paired_bootstrap(y, predictions["svm_s42"], predictions["bert_s42"], labels)
    if abs(boot["observed_delta"] - (official["bert_s42"]["macro_f1"] - official["svm_s42"]["macro_f1"])) > 1e-12:
        raise ValueError("Macro-F1 bootstrap berbeda dari perhitungan scikit-learn.")
    report = {
        "subset": "test", "data_revision": revision, "rows": len(test),
        "label_mapping_sha256": selection["label_mapping_sha256"], "frozen_model_version": selection["model_version"],
        "near_duplicate_report_sha256": sha256(ROOT / "data/processed/near_duplicate_report.json"),
        "artifacts": identities, "bert_truncated_test_rows": truncated, "batch_size_bert": batch_size,
        "metrics": {s: {m: {k: v for k, v in r.items() if k != "per_class"} for m, r in scores[s].items()} for s in SUBSETS},
        "subset_rows": {s: sum(keep[s]) for s in SUBSETS},
        "bert_seed_macro_f1": {s: seed_summary({seed: scores[s][f"bert_s{seed}"]["macro_f1"] for seed in BERT_SEEDS})
                               for s in SUBSETS},
        "paired_bootstrap_bert_s42_minus_svm_s42": boot,
        "confused_pairs": {m: confused_pairs(ids, texts, y, predictions[m]) for m in ("svm_s42", "bert_s42")},
        "environment": {"python": platform.python_version(), "os": platform.platform(),
                        "packages": {p: version(p) for p in ("torch", "transformers", "tokenizers", "numpy", "scikit-learn")}},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        names = list(predictions)
        write_csv(stage / "predictions.csv", ["test_id", "label", *names],
                  [[j, y[j], *(predictions[n][j] for n in names)] for j in ids])
        write_csv(stage / "per_class.csv",
                  ["label", "support", "svm_precision", "svm_recall", "svm_f1", "bert_precision", "bert_recall", "bert_f1"],
                  [[s["label"], s["support"], s["precision"], s["recall"], s["f1"], b["precision"], b["recall"], b["f1"]]
                   for s, b in zip(official["svm_s42"]["per_class"], official["bert_s42"]["per_class"])])
        for model in ("svm_s42", "bert_s42"):
            matrix = confusion(y, predictions[model], labels)
            write_csv(stage / f"confusion_{model}.csv", ["reference\\prediction", *labels],
                      [[label, *map(int, row)] for label, row in zip(labels, matrix)])
        report["predictions_sha256"] = sha256(stage / "predictions.csv")
        report["finished"] = datetime.now().astimezone().isoformat()
        (stage / "test_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                                                encoding="utf-8", newline="\n")
        stage.rename(output)
    print(f"Macro-F1 test SVM {official['svm_s42']['macro_f1']:.6f}, BERT s42 {official['bert_s42']['macro_f1']:.6f}. "
          f"Selisih {boot['observed_delta']:+.6f}, CI95 [{boot['ci95_low']:+.6f}, {boot['ci95_high']:+.6f}]. "
          f"Hasil di {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/test_eval")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    run(args.data_dir, args.output, args.batch_size)
