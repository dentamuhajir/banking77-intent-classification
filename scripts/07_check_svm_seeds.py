"""Periksa variasi seed pelatihan LinearSVC pada konfigurasi terpilih."""

import csv
import json
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import joblib
import sklearn
from scipy.sparse import csr_matrix
from sklearn.svm._classes import _validate_dual_parameter

from svm_common import fit_svm, load_json, read_development_data, sha256


ROOT = Path(__file__).resolve().parents[1]


def main():
    results = ROOT / "artifacts/results"
    report = load_json(results / "svm_tuning_colab.json")
    data = read_development_data(ROOT / "data")
    winner = report["winner"]
    solver = report["solver"]
    if data.split_hash != report["split_sha256"] or sklearn.__version__ != report["scikit_learn"]:
        raise ValueError("Split atau versi scikit-learn berbeda dari tuning.")
    # Panggil aturan pemilihan solver milik versi scikit-learn eksperimen.
    shape = (len(data.fit_y), winner["vocabulary_size"])
    dual = _validate_dual_parameter(solver["dual"], solver["loss"], solver["penalty"],
                                    solver["multi_class"], csr_matrix(shape))
    reference = results / report["predictions_filename"]
    if sha256(reference) != report["predictions_sha256"]:
        raise ValueError("Checksum prediksi acuan berbeda.")
    with reference.open(encoding="utf-8", newline="") as stream:
        baseline = list(csv.DictReader(stream))
    if [int(r["train_row_id"]) for r in baseline] != data.val_ids or [r["label"] for r in baseline] != data.val_y:
        raise ValueError("ID atau label acuan berbeda dari validasi.")
    predictions = {42: [r["prediction"] for r in baseline]}
    models = ROOT / "artifacts/models"
    runs = [{"seed": 42, "validation_macro_f1": winner["validation_macro_f1"], "converged": winner["converged"],
             "iterations": winner["iterations"], "model_filename": report["model_filename"],
             "model_sha256": report["model_sha256"], "changed_vs_seed42": 0}]
    with TemporaryDirectory(dir=models) as tmp:
        stage = Path(tmp)
        for seed in ((13, 2026) if dual else ()):
            model, pred, score, converged = fit_svm(data, (winner["ngram_min"], winner["ngram_max"]),
                                                    winner["min_df"], winner["C"], seed=seed)
            file = stage / f"svm_tuned_seed{seed}.joblib"
            joblib.dump(model, file, compress=3)
            if list(joblib.load(file).predict(data.val_text)) != list(pred):
                raise ValueError("Prediksi berubah saat dimuat ulang.")
            predictions[seed] = list(pred)
            runs.append({"seed": seed, "validation_macro_f1": score, "converged": converged,
                         "iterations": int(model["svm"].n_iter_), "model_filename": file.name,
                         "model_sha256": sha256(file), "changed_vs_seed42": int((pred != predictions[42]).sum())})
        table = stage / "svm_seeds_validation_predictions.csv"
        with table.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["train_row_id", "label", *[f"seed_{s}" for s in predictions]])
            writer.writerows(zip(data.val_ids, data.val_y, *predictions.values()))
        scores = [r["validation_macro_f1"] for r in runs]
        summary = {"data_revision": data.revision, "split_sha256": data.split_hash, "split_seed": data.split_seed,
                   "scikit_learn": sklearn.__version__, "fitting_rows": shape[0], "features": shape[1],
                   "validation_rows": len(data.val_ids), "effective_dual": bool(dual), "solver": solver,
                   "runs": runs, "mean_validation_macro_f1": mean(scores),
                   "sample_sd_validation_macro_f1": stdev(scores) if len(scores) > 1 else None,
                   "predictions_sha256": sha256(table)}
        output = stage / "svm_seeds_validation.json"
        output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        for file in stage.glob("*.joblib"):
            file.replace(models / file.name)
        table.replace(results / table.name)
        output.replace(results / output.name)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
