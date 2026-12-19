"use client";

import { useState } from "react";
import { classify, type Classification } from "@/lib/api";

const MAX_CHARS = 2000;
const EXAMPLES = ["When will my card arrive?", "My top up didn't go through.", "Why do I need to verify my identity?"];

export default function ClassifyPage() {
  const [text, setText] = useState("");
  const [result, setResult] = useState<Classification | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const trimmed = text.trim();

  async function submit(event: React.FormEvent) {
    event.preventDefault();
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      setResult(await classify(text));
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <section>
      <h1>Klasifikasi Pertanyaan</h1>
      <p className="hint">
        Masukkan <strong>satu pertanyaan layanan perbankan berbahasa Inggris</strong>. Model memilih satu dari 77
        intent Banking77. Pertanyaan di luar domain atau berbahasa lain tetap akan diberi salah satu label tersebut.
      </p>
      <form onSubmit={submit}>
        <textarea
          value={text}
          onChange={(e) => setText(e.target.value)}
          rows={4}
          placeholder="Contoh: When will my card arrive?"
          aria-label="Pertanyaan"
        />
        <div className="row">
          <span className={trimmed.length > MAX_CHARS ? "count over" : "count"}>
            {trimmed.length} / {MAX_CHARS} karakter
          </span>
          <button type="submit" disabled={loading || trimmed.length === 0 || trimmed.length > MAX_CHARS}>
            {loading ? "Memproses…" : "Klasifikasikan"}
          </button>
        </div>
      </form>
      <div className="examples">
        Coba:{" "}
        {EXAMPLES.map((example) => (
          <button key={example} type="button" className="chip" onClick={() => setText(example)}>
            {example}
          </button>
        ))}
      </div>
      {error && <p className="error" role="alert">{error}</p>}
      {result && (
        <div className="result" aria-live="polite">
          <div className="label">Intent</div>
          <div className="intent">{result.intent}</div>
          <dl>
            <dt>Versi model</dt>
            <dd>{result.model_version}</dd>
            <dt>Waktu prediksi model</dt>
            <dd>{result.pipeline_latency_ms.toFixed(1)} ms</dd>
            <dt>ID riwayat</dt>
            <dd>#{result.prediction_id}</dd>
          </dl>
        </div>
      )}
    </section>
  );
}
