# Simulasi Sistem Antrean Restoran (M/G/c)

Repository ini berisi kode simulasi SimPy untuk tugas pemodelan sistem antrean. 

## DISCLAIMER PENTING
1. JANGAN ASAL DOWNLOAD ZIP! Disarankan pakai git clone biar rapi.
2. JANGAN SENTUH FOLDER src/ SEMBARANGAN. Kodenya sudah lolos 55 unit test. Ubah sedikit bisa bikin error.
3. BASELINE WAIT TIME = 0 MENIT. Ini bukan bug. n_servers diset 59 (Peak Concurrency) supaya nggak overload. Tugas Anggota 5 nge-test skenario kalau server dikurangin (misal 27 atau 10).
4. CATATAN ANGGOTA 3: Prototipe Excel pakai asumsi service time 5 menit, padahal data asli data.xlsx rata-ratanya 22.01 menit (Lognormal). Sinkronkan buat laporan!

## CARA SETUP
Buka terminal (Linux/Mac) atau CMD/Git Bash (Windows), lalu:
1. git clone https://github.com/zaidangana/restaurant-sim.git
2. cd restaurant-sim
3. python3 -m venv env
4. source env/bin/activate (Windows pake: env\Scripts\activate)
5. pip install -r requirements.txt

## CARA PAKAI UNTUK ANGGOTA 5 (Skenario)
Bikin file baru di folder config/, misal config/skenario_A.yaml, isinya:
name: "Skenario A - Server Dikurangin"
n_servers: 10
n_customers: 134
service:
  dist: "lognorm"
  shape: 0.26619
  scale: 21.2277

Jalankan di terminal:
python scripts/run_scenario.py --config config/skenario_A.yaml --seed 42 --output outputs/baseline/skenario_A.csv

## CARA PAKAI UNTUK ANGGOTA 6 (30 Replikasi)
Looping pakai bash script dengan seed berbeda (1-30):
for i in {1..30}
do
   python scripts/run_scenario.py --config config/default.yaml --seed $i --output outputs/scenarios/rep_$i.csv
done
Dari CSV per-replikasi itu, tinggal diolah di SPSS/Minitab buat CI 95% & ANOVA.

Semua asumsi detail bisa dibaca di file SPEC.md.
