"""Latih satu baseline pada indeks fitting resmi proyek dan ukur macro-F1 validasi."""

import argparse
import json
import platform
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import sklearn
from svm_common import fit_svm, read_development_data, sha256


ROOT = Path(__file__).resolve().parents[1]
DEMO = "When will my card arrive?"


def train(data_dir, output_dir, run_name):
    data = read_development_data(data_dir)
    pipeline, predictions, score, converged = fit_svm(data, (1, 1), 1, 1.0)
    demo_label = pipeline.predict([DEMO])[0]

    model_path = output_dir / "models" / f"svm_baseline_{run_name}.joblib"
    result_path = output_dir / "results" / f"svm_baseline_{run_name}.json"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=model_path.parent) as tmp:
        staged = Path(tmp) / model_path.name
        joblib.dump(pipeline, staged, compress=3)
        restored = joblib.load(staged)
        if (restored.predict(data.val_text) != predictions).any() or restored.predict([DEMO])[0] != demo_label:
            raise ValueError("Prediksi berubah sesudah pipeline dimuat ulang")
        report = {
            "run": run_name, "python": platform.python_version(), "platform": platform.platform(),
            "scikit_learn": sklearn.__version__, "data_revision": data.revision,
            "split_sha256": data.split_hash, "split_seed": data.split_seed,
            "fitting_rows": len(data.fit_y), "validation_rows": len(data.val_ids), "classes": len(data.labels),
            "ngram_range": [1, 1], "min_df": 1, "C": 1.0, "svm_seed": 42,
            "max_iter": 1000, "iterations": int(pipeline["svm"].n_iter_),
            "converged": converged,
            "validation_macro_f1": float(score), "reload_matches": len(predictions),
            "demo_text": DEMO, "demo_label": str(demo_label),
            "model_filename": model_path.name, "model_sha256": sha256(staged),
        }
        staged.replace(model_path)
    with TemporaryDirectory(dir=result_path.parent) as tmp:
        staged = Path(tmp) / result_path.name
        staged.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        staged.replace(result_path)
    print(f"Macro-F1 validasi = {score:.6f}\n{DEMO} -> {demo_label}\n{result_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-name", choices=("local", "colab"), required=True)
    args = parser.parse_args()
    train(args.data_dir, args.output_dir, args.run_name)
