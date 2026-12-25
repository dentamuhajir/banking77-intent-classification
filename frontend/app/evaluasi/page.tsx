"use client";

import { useEffect, useState } from "react";
import { getMetrics } from "@/lib/api";

type Row = { accuracy: number; macro_precision: number; macro_recall: number; macro_f1: number; rows: number };
type Round = { pipeline: string; order_seed: number; median_ms: number; p95_ms: number };

const f = (x: number | undefined, digits = 4) => (x === undefined || x === null ? "—" : x.toFixed(digits).replace(".", ","));
const NAMES: Record<string, string> = { svm: "TF-IDF–SVM", bert: "BERT", svm_s42: "TF-IDF–SVM (seed 42)", bert_s42: "BERT (seed 42)" };
const SUBSETS: Record<string, string> = {
  official: "Test resmi",
  without_exact: "Tanpa teks identik dengan train",
  without_exact_or_near: "Tanpa teks identik/hampir identik",
};

const ORDER = ["svm", "bert"];

function LatencyTable({ rounds, title }: { rounds: Round[]; title: string }) {
  return (
    <>
      <h3>{title}</h3>
      <table>
        <thead>
          <tr><th>Pipeline</th><th className="num">Seed urutan</th><th className="num">Median (ms)</th><th className="num">p95 (ms)</th></tr>
        </thead>
        <tbody>
          {[...rounds]
            .sort((a, b) => ORDER.indexOf(a.pipeline) - ORDER.indexOf(b.pipeline) || a.order_seed - b.order_seed)
            .map((r) => (
            <tr key={`${r.pipeline}-${r.order_seed}`}>
              <td>{NAMES[r.pipeline] ?? r.pipeline}</td>
              <td className="num">{r.order_seed}</td>
              <td className="num">{f(r.median_ms, 3)}</td>
              <td className="num">{f(r.p95_ms, 3)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </>
  );
}

export default function EvaluationView() {
  const [m, setM] = useState<Record<string, any> | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    getMetrics().then(setM).catch((e: Error) => setError(e.message));
  }, []);

  if (error) return <section><h1>Evaluasi Model</h1><p className="error" role="alert">{error}</p></section>;
  if (!m) return <section><h1>Evaluasi Model</h1><p>Memuat…</p></section>;

  const sel = m.model_selection;
  const test = m.test_evaluation;
  const boot = test?.paired_bootstrap_bert_s42_minus_svm_s42;
  const seeds = test?.bert_seed_macro_f1?.official;

  return (
    <section>
      <h1>Evaluasi Model</h1>
      <p className="hint">
        Model yang melayani prototipe: <code>{m.serving_model_version ?? "belum dimuat"}</code>. Model dipilih pada data
        validasi sebelum evaluasi test (aturan toleransi macro-F1 {f(sel.absolute_tolerance, 3)}). Semua angka dibaca dari
        berkas hasil eksperimen.
      </p>

      <h2>Keputusan pada validasi</h2>
      <table>
        <thead><tr><th>Pipeline</th><th className="num">Macro-F1 validasi</th><th className="num">Median latency (ms)</th></tr></thead>
        <tbody>
          {(["svm", "bert"] as const).map((k) => (
            <tr key={k} className={sel.model === k ? "chosen" : ""}>
              <td>{NAMES[k]}{sel.model === k ? " ✓ dipilih" : ""}</td>
              <td className="num">{f(sel.validation_macro_f1[k])}</td>
              <td className="num">{f(sel.median_latency_ms[k], 3)}</td>
            </tr>
          ))}
        </tbody>
      </table>

      <h2>Kualitas pada test resmi</h2>
      {!test ? (
        <p>Hasil evaluasi test belum tersedia.</p>
      ) : (
        <>
          <table>
            <thead>
              <tr><th>Pipeline</th><th className="num">Accuracy</th><th className="num">Macro-P</th><th className="num">Macro-R</th><th className="num">Macro-F1</th></tr>
            </thead>
            <tbody>
              {(["svm_s42", "bert_s42"] as const).map((k) => {
                const r: Row = test.metrics.official[k];
                return (
                  <tr key={k}>
                    <td>{NAMES[k]}</td>
                    <td className="num">{f(r.accuracy)}</td>
                    <td className="num">{f(r.macro_precision)}</td>
                    <td className="num">{f(r.macro_recall)}</td>
                    <td className="num">{f(r.macro_f1)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          <p>
            Selisih macro-F1 BERT − SVM: <strong>{boot.observed_delta >= 0 ? "+" : ""}{f(boot.observed_delta)}</strong>, interval
            bootstrap 95% [{f(boot.ci95_low)}; {f(boot.ci95_high)}] dari {boot.replicates} replikasi. BERT tiga seed: rata-rata{" "}
            {f(seeds.mean)}, simpangan baku {f(seeds.sample_sd)}.
          </p>
          <h3>Analisis sensitivitas (macro-F1)</h3>
          <table>
            <thead><tr><th>Subset</th><th className="num">n</th><th className="num">TF-IDF–SVM</th><th className="num">BERT</th></tr></thead>
            <tbody>
              {Object.keys(SUBSETS).map((s) => (
                <tr key={s}>
                  <td>{SUBSETS[s]}</td>
                  <td className="num">{test.subset_rows[s]}</td>
                  <td className="num">{f(test.metrics[s].svm_s42.macro_f1)}</td>
                  <td className="num">{f(test.metrics[s].bert_s42.macro_f1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </>
      )}

      <h2>Latency satu pertanyaan di CPU</h2>
      <p className="hint">
        Waktu dari teks masuk hingga label keluar, batch 1, satu thread, setelah model dimuat. CPU:{" "}
        {m.validation_benchmark?.environment?.cpu ?? "—"}.
      </p>
      {m.validation_benchmark && <LatencyTable rounds={m.validation_benchmark.rounds} title="Validasi (2.000 pertanyaan)" />}
      {m.test_benchmark ? (
        <LatencyTable rounds={m.test_benchmark.rounds} title="Test resmi (3.080 pertanyaan)" />
      ) : (
        <p>Benchmark latency pada test belum tersedia.</p>
      )}
    </section>
  );
}
