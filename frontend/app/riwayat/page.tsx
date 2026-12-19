"use client";

import { useCallback, useEffect, useState } from "react";
import { listPredictions, type HistoryPage } from "@/lib/api";

const PAGE_SIZE = 10;

export default function HistoryView() {
  const [page, setPage] = useState(0);
  const [data, setData] = useState<HistoryPage | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setError(null);
    try {
      setData(await listPredictions(PAGE_SIZE, page * PAGE_SIZE));
    } catch (e) {
      setError((e as Error).message);
    }
  }, [page]);

  useEffect(() => {
    load();
  }, [load]);

  const pages = data ? Math.max(1, Math.ceil(data.total / PAGE_SIZE)) : 1;

  return (
    <section>
      <h1>Riwayat Prediksi</h1>
      <p className="hint">Prediksi terbaru tampil paling atas. Data dibaca dari SQLite melalui API.</p>
      {error && <p className="error" role="alert">{error}</p>}
      {data && data.total === 0 && <p>Belum ada prediksi. Coba klasifikasikan satu pertanyaan.</p>}
      {data && data.total > 0 && (
        <>
          <table>
            <thead>
              <tr>
                <th>#</th>
                <th>Waktu</th>
                <th>Pertanyaan</th>
                <th>Intent</th>
                <th>Model</th>
                <th className="num">ms</th>
              </tr>
            </thead>
            <tbody>
              {data.items.map((item) => (
                <tr key={item.id}>
                  <td>{item.id}</td>
                  <td>{new Date(item.created_at).toLocaleString("id-ID")}</td>
                  <td className="text">{item.input_text}</td>
                  <td><code>{item.predicted_intent}</code></td>
                  <td>{item.model_version}</td>
                  <td className="num">{item.pipeline_latency_ms.toFixed(1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <div className="row pager">
            <button type="button" onClick={() => setPage((p) => p - 1)} disabled={page === 0}>
              ‹ Sebelumnya
            </button>
            <span>
              Halaman {page + 1} dari {pages} · {data.total} prediksi
            </span>
            <button type="button" onClick={() => setPage((p) => p + 1)} disabled={page + 1 >= pages}>
              Berikutnya ›
            </button>
          </div>
        </>
      )}
    </section>
  );
}
