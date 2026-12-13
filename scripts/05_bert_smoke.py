"""Uji satu langkah AdamW dan pemuatan ulang checkpoint BERT pada GPU Colab."""

import argparse
import hashlib
import json
import platform
import random
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from svm_common import load_json, read_development_data, sha256


MODEL = "google-bert/bert-base-uncased"
REVISION = "86b5e0934494bd15c9632b12f734a8a67f723594"
SEED = 42
BATCH_SIZE = 16
MAX_LENGTH = 128


def prepare_batch(project):
    data_dir = project / "data"
    data = read_development_data(data_dir)
    reference = load_json(project / "results/svm_tuning_colab.json")
    mapping = data_dir / "processed/label_mapping.json"
    if (data.split_hash != reference["split_sha256"] or sha256(mapping) != reference["label_mapping_sha256"]
            or data.revision != reference["data_revision"] or data.split_seed != SEED):
        raise ValueError("Split, pemetaan label, atau revisi data berbeda dari eksperimen SVM.")
    label_to_id = {label: i for i, label in enumerate(data.labels)}
    if (len(label_to_id) != 77 or data.labels != load_json(data_dir / "raw/categories.json")
            or label_to_id != load_json(mapping)["label_to_id"]):
        raise ValueError("Urutan 77 intent berbeda dari pemetaan resmi.")
    positions = random.Random(SEED).sample(range(len(data.fit_y)), BATCH_SIZE)
    fit_ids = load_json(data_dir / "processed/split_indices.json")["fitting_row_ids"]
    metadata = {
        "data_revision": data.revision, "split_sha256": data.split_hash,
        "label_mapping_sha256": sha256(mapping), "split_seed": data.split_seed,
        "fitting_rows": len(data.fit_y), "validation_rows": len(data.val_y),
        "fit_row_ids": [fit_ids[i] for i in positions],
    }
    return [data.fit_text[i] for i in positions], [label_to_id[data.fit_y[i]] for i in positions], label_to_id, metadata


def run(project):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, set_seed

    if not torch.cuda.is_available():
        raise RuntimeError("Pilih Runtime → Change runtime type → T4 GPU, lalu jalankan semua sel.")
    texts, targets, label_to_id, metadata = prepare_batch(project)
    set_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    id_to_label = {i: label for label, i in label_to_id.items()}
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, revision=REVISION, use_safetensors=True, num_labels=len(label_to_id),
        id2label=id_to_label, label2id=label_to_id,
    ).to("cuda")
    token_options = dict(truncation=True, max_length=MAX_LENGTH, padding=True, return_tensors="pt")
    inputs = tokenizer(texts, **token_options).to("cuda")
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    initial_weights = model.classifier.weight.detach().clone()
    loss = model(**inputs, labels=torch.tensor(targets, device="cuda")).loss
    if not torch.isfinite(loss).item():
        raise ValueError("Loss BERT tidak berhingga.")
    loss.backward()
    optimizer.step()
    if torch.equal(initial_weights, model.classifier.weight):
        raise ValueError("Bobot classifier tidak berubah setelah langkah AdamW.")
    model.eval()
    with torch.inference_mode():
        logits = model(**inputs).logits
    if logits.shape != (BATCH_SIZE, 77) or not torch.isfinite(logits).all().item():
        raise ValueError("Keluaran classifier harus berupa 16 × 77 logit berhingga.")
    models = project / "models"
    results = project / "results"
    models.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    checkpoint = models / f"bert_smoke_{uuid4().hex}"
    with TemporaryDirectory(dir=models) as tmp:
        staged = Path(tmp) / "checkpoint"
        model.save_pretrained(staged, safe_serialization=True)
        tokenizer.save_pretrained(staged)
        del optimizer, model
        restored_tokenizer = AutoTokenizer.from_pretrained(staged, local_files_only=True)
        restored = AutoModelForSequenceClassification.from_pretrained(staged, local_files_only=True).to("cuda").eval()
        if restored.config.id2label != id_to_label or restored.config.label2id != label_to_id:
            raise ValueError("Pemetaan intent berubah saat checkpoint dimuat ulang.")
        restored_inputs = restored_tokenizer(texts, **token_options).to("cuda")
        if inputs.keys() != restored_inputs.keys() or any(not torch.equal(inputs[k], restored_inputs[k]) for k in inputs):
            raise ValueError("Tokenisasi berubah setelah tokenizer dimuat ulang.")
        with torch.inference_mode():
            restored_logits = restored(**restored_inputs).logits
        torch.testing.assert_close(logits, restored_logits, rtol=1e-5, atol=1e-6)
        predictions = logits.argmax(dim=1)
        matches = (predictions == restored_logits.argmax(dim=1)).sum().item()
        if matches != BATCH_SIZE:
            raise ValueError("Label prediksi berubah setelah checkpoint dimuat ulang.")
        checksums = {}
        for file in sorted(staged.iterdir()):
            with file.open("rb") as stream:
                checksums[file.name] = hashlib.file_digest(stream, "sha256").hexdigest()
        staged.rename(checkpoint)
    report = {
        "status": "passed", **metadata, "model": MODEL, "revision": REVISION,
        "seed": SEED, "batch_size": BATCH_SIZE, "max_length": MAX_LENGTH, "training_steps": 1,
        "optimizer": "AdamW", "learning_rate": 2e-5, "weight_decay": 0.01,
        "loss": loss.item(), "reload_matches": matches, "predicted_ids": predictions.tolist(),
        "target_ids": targets, "gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "packages": {p: version(p) for p in ("torch", "transformers", "tokenizers", "safetensors", "scikit-learn")},
        "checkpoint": checkpoint.relative_to(project).as_posix(), "checkpoint_sha256": checksums,
    }
    with TemporaryDirectory(dir=results) as tmp:
        path = Path(tmp) / "bert_smoke_colab.json"
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        path.replace(results / path.name)
    print(f"Uji BERT lulus. GPU {report['gpu']}. Prediksi cocok {matches}/{BATCH_SIZE}.", flush=True)
    print(results / "bert_smoke_colab.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    args = parser.parse_args()
    run(args.project)
