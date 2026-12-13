"""Muat sekali, lalu prediksi satu teks pada CPU untuk benchmark dan layanan."""

import joblib
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def load_svm_predictor(path):
    pipeline = joblib.load(path)

    def predict(text):
        return str(pipeline.predict([text])[0])

    return predict


def load_bert_predictor(folder, labels, max_length):
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, truncation_side="right")
    model = AutoModelForSequenceClassification.from_pretrained(
        folder, local_files_only=True, use_safetensors=True,
    ).to("cpu").eval()
    if model.config.id2label != dict(enumerate(labels)) or model.config.label2id != {v: i for i, v in enumerate(labels)}:
        raise ValueError("Pemetaan kelas BERT berbeda dari 77 intent resmi.")

    @torch.inference_mode()
    def predict(text):
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
        return model.config.id2label[int(model(**inputs).logits.argmax(dim=1).item())]

    return predict
