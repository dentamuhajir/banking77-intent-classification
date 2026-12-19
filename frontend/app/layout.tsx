import type { Metadata } from "next";
import Link from "next/link";
import "./globals.css";

export const metadata: Metadata = {
  title: "Klasifikasi Intent Banking77",
  description: "Prototipe klasifikasi intent layanan perbankan dengan model BERT terpilih",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="id">
      <body>
        <header className="topbar">
          <span className="brand">Banking77 Intent</span>
          <nav>
            <Link href="/">Klasifikasi</Link>
            <Link href="/riwayat">Riwayat</Link>
            <Link href="/evaluasi">Evaluasi</Link>
          </nav>
        </header>
        <main>{children}</main>
        <footer>
          Prototipe penelitian. Tidak terhubung dengan transaksi bank dan tidak memberikan nasihat keuangan.
        </footer>
      </body>
    </html>
  );
}
