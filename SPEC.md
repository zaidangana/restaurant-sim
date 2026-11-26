# SPEC — Baseline Simulasi Antrean Kantin (M/G/c)

Status: baseline v0.1.0 · Sumber data: `data/data.xlsx` (sheet `retro_data`)
Prototipe pembanding: `data/Prototipe_Spreadsheet_Antrean_Orang3.xlsx`

## 1. Tujuan
Membangun model antrean diskret (SimPy) untuk layanan kantin, mengukur
**waktu tunggu**, **utilisasi server**, dan **waktu selesai** pada konfigurasi
baseline. Model adalah *terminating simulation*: horizon = data historis,
bukan sistem steady-state tanpa batas.

## 2. Data
| Item | Nilai |
|---|---|
| Baris mentah | 173 |
| `filter_$ == 1` (dipakai) | 134 |
| Dikecualikan | 39 |
| Rentang `ordertime` | 11:32 – 13:27 (692 – 807 menit) |
| Rentang `servicetime` | s.d. 13:42 (822 menit) |
| Duplikat `anketno` | 0 |
| Token `#NULL!` pada kolom waktu | 0 (penanganan tetap disediakan) |

Aturan pembersihan (`src/loader.py`):
1. Baca `ordertime`/`servicetime` yang bisa berupa `datetime.time`, string
   `HH:MM[:SS]`, atau fraksi hari; konversi ke **menit sejak tengah malam**.
2. Buang baris dengan waktu tidak valid / token null (`#NULL!`, `#N/A`, kosong).
3. Buang baris dengan `servicetime < ordertime` (tidak mungkin dalam satu hari).
4. `duration_min = servicetime - ordertime`.
5. Filter `filter_$ == 1`.
6. Urutkan naik berdasarkan (`order_min`, `anketno`).

`inter_arrival_min[i] = order_min[i] - order_min[i-1]`, baris pertama = 0 dan
tidak dipakai sebagai sampel. 88 dari 133 selisih bernilai 0 (kedatangan
serentak) sehingga distribusi kontinu (mis. eksponensial) tidak memadai —
karena itu **empirical bootstrap**.

## 3. Distribusi waktu pelayanan
`duration_min` (asumsi: durasi dari pesan sampai selesai dilayani) di-fit
dengan `scipy.stats`, `floc=0`, n = 134.

| Distribusi | Parameter | KS stat | KS p | AIC |
|---|---|---|---|---|
| Gamma | shape=13.8963, scale=1.5842 | 0.1779 | 0.0003 | 853.7 |
| **Lognormal (dipilih)** | s=0.26619, scale=21.2277 | **0.1632** | 0.0014 | **848.4** |
| Weibull-min | c=3.799, scale=24.354 | 0.1976 | 0.0000 | 873.0 |
| Eksponensial | scale=22.015 | 0.4941 | 0.0000 | 1098.6 |

Seleksi: **KS terkecil**, tie-break AIC → Lognormal.
Deskriptif: mean 22.015, sd 6.145, min 15, median 20, maks 38.

Catatan kejujuran statistik: p-value KS < 0.05 untuk semua kandidat karena
data berupa menit bulat (diskret) dan n kecil; fitting dipakai sebagai
aproksimasi, bukan bukti distribusi sebenarnya. Ini dilaporkan di
`summary.json`, bukan disembunyikan.

## 4. Peak concurrency dan jumlah server
Untuk setiap pelanggan dibentuk interval `[ordertime, servicetime)`.
Concurrency pada waktu t = jumlah interval yang memuat t.

- Peak = **59** pelanggan pada **12:22** (menit 742)
- Rata-rata concurrency = 22.69
- Offered load = 134 × 22.015 / 115 = **25.65** erlang
- Server minimum stabil (ρ < 1) = **27** (ceil(25.65) + 1)

`n_servers` baseline = **59** (peak concurrency, sesuai SPEC tugas): pada level
ini seluruh pelanggan historis tertampung tanpa antre, sehingga baseline
merepresentasikan **batas kapasitas puncak**, bukan konfigurasi hemat biaya.
Konsekuensi yang harus dibaca bersama hasil: utilisasi rendah (0.342 pada replikasi baseline) dan
waktu tunggu ≈ 0. Skenario 1/2/3 server milik Anggota 3 berada jauh di bawah
batas ini (ρ = 25.65 / 12.83 / 8.55) sehingga antreannya eksplosif — perbandingan
itu ada di luar baseline ini.

## 5. Model SimPy
- Sumber daya: `simpy.Resource(capacity=n_servers)`, disiplin **FCFS**.
- Kedatangan: `arrivals[0] = 0`; `arrivals[i] = arrivals[i-1] + bootstrap(ia_samples)`.
- Waktu pelayanan: `lognorm.rvs(s, loc=0, scale)`, dipotong minimum 1e-9.
- `server_id` = id terkecil yang bebas (heap), dipakai untuk audit.
- Seed tunggal `numpy.random.default_rng(seed)`; `seed = 20261126`
  (disamakan dengan prototipe Anggota 3 agar perbandingan adil).
- n_customers baseline = 134 (populasi hasil filter).

Kontrak `run_simulation()` → DataFrame kolom:
`customer_id, arrival_time, wait_time, service_time, departure_time, server_id`
dengan `departure_time = arrival_time + wait_time + service_time`.

## 6. Metrik baseline (`src/runner.py`)
- `mean_wait_min`, `p95_wait_min`, `pct_customers_waiting`
- `utilization = Σ service_time / (n_servers × max(departure_time))`
- `makespan_min = max(departure_time)`, `throughput_per_hour`
- concurrency time-series (untuk plot)

## 7. Cross-check prototipe Anggota 3
Prototipe memakai **semua 173 baris**, waktu pelayanan **eksponensial
mean = 5 menit (asumsi eksplisit, bukan pengukuran)**, U tetap seed 20261126,
FCFS berbasis "server tersedia paling awal". Yang diverifikasi otomatis oleh
`fitting.crosscheck_prototype()`:
- jumlah baris prototipe (173) vs data terfilter (134)
- mean pelayanan prototipe (5.0) vs hasil fit (22.015) → rasio 4.40
- KS data terhadap `expon(scale=5)` = 0.950 → asumsi prototipe ditolak keras
- struktur FCFS & seed identik (dipakai di model)

## 8. Definisi selesai
`pytest tests/ -q` hijau, `python -m src.runner` menghasilkan
`outputs/baseline/{baseline.csv, summary.json, wait_time_distribution.png,
system_concurrency.png}`, dan `summary.json` memuat blok `dataset`, `fitting`,
`simulation`, `crosscheck`, `capacity_note`.
