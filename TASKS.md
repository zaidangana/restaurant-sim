# TASKS — Baseline Simulasi (Anggota 4)

## Fase 0 — Inspeksi data
- [x] Baca `data/data.xlsx` (sheet `retro_data`, 173 baris)
- [x] Cek token `#NULL!`, tipe kolom waktu, duplikasi `anketno`
- [x] Baca prototipe Anggota 3 (asumsi, seed, struktur FCFS)

## Fase 1 — Dokumen
- [x] `SPEC.md` — model M/G/c, filter, fitting, bootstrap, peak concurrency
- [x] `AGENTS.md` — aturan repo
- [x] `TASKS.md` — checklist ini
- [x] `.github/workflows/ci.yml` — CI jalankan pytest

## Fase 2 — Kode `src/`
- [x] `loader.py` — baca Excel, filter `filter_$ == 1`, buang `#NULL!`,
      hasilkan frame bersih + inter-arrival
- [x] `fitting.py` — fit Gamma/Lognormal + KS, peak concurrency,
      `read_prototype()` + cross-check parameter
- [x] `model.py` — `run_simulation()` SimPy, kembalikan DataFrame per pelanggan
- [x] `runner.py` — satu run, tulis CSV + JSON + 2 PNG ke `outputs/baseline/`

## Fase 3 — CLI & config
- [x] `config/default.yaml` — parameter hasil hitungan dataset
- [x] `scripts/run_scenario.py` — `--config --seed --output`

## Fase 4 — Test
- [x] `tests/test_loader.py`
- [x] `tests/test_fitting.py`
- [x] `tests/test_model.py`
- [x] `tests/test_config.py` — config konsisten dengan hasil fit ulang
- [x] `python -m pytest tests/ -q` hijau (55 passed)
- [x] `python -m src.runner` menghasilkan artefak baseline

## Fase 5 — Rilis
- [ ] `git add . && git commit -m "feat: complete baseline simulation"`
- [ ] `git push -u origin main`
