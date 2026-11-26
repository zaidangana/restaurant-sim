# AGENTS.md — Aturan Kerja Repo

## Batas keras
1. **Jangan mengubah isi `data/*.xlsx`.** File Excel adalah sumber kebenaran
   dan bersifat read-only. Semua transformasi dilakukan di memori.
2. **Jangan memakai data dummy.** Setiap angka di `outputs/` harus berasal dari
   `data/data.xlsx` lewat `src/loader.py`.
3. **Fokus baseline.** Tidak menambah optimasi, multi-replikasi, atau dashboard
   sebelum baseline hijau dan ter-commit.
4. Jangan menambah dependensi baru tanpa memperbarui `requirements.txt`.

## Gaya kode
- Python 3.10+ (dikembangkan di 3.14), `from __future__ import annotations`.
- `numpy` untuk angka, `pandas` untuk tabel, `scipy.stats` untuk fitting,
  `simpy` untuk model, `matplotlib` (backend Agg) untuk plot.
- Semua fungsi publik punya docstring singkat dan tipe balik eksplisit.
- Seed wajib eksplisit; tidak ada sumber acak global (`np.random.seed`).

## Verifikasi wajib sebelum commit
```bash
python -m pytest tests/ -q          # harus hijau
python -m src.runner                # menghasilkan outputs/baseline/*
```
Artefak baseline yang diharapkan: `baseline.csv`, `summary.json`,
`wait_time_distribution.png`, `system_concurrency.png`.

## Konvensi commit
`feat: ...`, `fix: ...`, `test: ...`, `docs: ...`. Commit baseline tunggal:
`feat: complete baseline simulation`.

## Larangan
- Jangan commit `env/`, `__pycache__/`, `.pytest_cache/`, file sementara.
- Jangan menaruh kredensial atau path absolut milik mesin lokal di kode.
