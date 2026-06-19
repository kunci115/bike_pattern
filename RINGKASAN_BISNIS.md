# Ringkasan Bisnis — Penyewaan Sepeda Seoul

Dokumen ini menerjemahkan data & model jadi bahasa bisnis.
Tanpa istilah teknis. Fokus: kapan ramai, apa pendorong, apa aksinya.

> **Cara regenerasi:** `python business_report.py`
> Script ini yang menghasilkan grafik + tabel pendorong di bawah.
> Logika mapping fitur teknis → istilah bisnis ada di bagian
> `KONFIGURASI MAPPING` dalam [business_report.py](business_report.py).

![Ringkasan Bisnis](outputs/plots/business_summary.png)

---

## 5 Temuan Utama

### 1. Dua jam puncak: pagi (08:00) & sore (18:00)
- Jam **18:00 = 1.554 sepeda** rata-rata (paling ramai)
- Jam **08:00 = 1.050 sepeda** (puncak pagi)
- Jam **04:00 = 137 sepeda** (paling sepi)
- Pola = jam berangkat & pulang kerja. Ini transportasi komuter, bukan rekreasi.

**Aksi:** Tambah stok sepeda sebelum jam 08:00 dan 17:00. Servis/charge di tengah malam (jam sepi).

### 2. Cuaca panas = paling ramai. Dingin = anjlok
| Musim | Rata-rata sewa | vs Musim Panas |
|---|---|---|
| Panas | 1.034 | 100% |
| Gugur | 924 | 89% |
| Semi | 746 | 72% |
| **Dingin** | **226** | **22%** |

Musim panas **4,5x** lebih ramai dari musim dingin.

**Aksi:** Geser armada & staf ke musim panas. Musim dingin: kurangi operasional, hemat biaya.

### 3. Suhu pendorong terbesar
- Di bawah 0°C: 200 sepeda
- 20–30°C: 1.150 sepeda (**naik ~6x**)
- Setiap kenaikan suhu = lonjakan permintaan, sampai batas ~30°C.

**Aksi:** Pakai ramalan cuaca harian buat atur jumlah sepeda. Hari hangat = siapkan lebih banyak.

### 4. Hujan memangkas permintaan ~78%
- Kering: 766 sepeda
- Hujan: 167 sepeda

**Aksi:** Hari hujan, alihkan sumber daya. Jangan over-stock. Bisa untuk maintenance terjadwal.

### 5. Hari libur lebih sepi dari hari kerja
- Hari kerja: 739 | Hari libur: 529 (turun ~28%)
- Sekali lagi menegaskan: pengguna utama = komuter kerja.

**Aksi:** Promo akhir pekan/libur untuk angkat permintaan rekreasi.

---

## Apa yang Mendorong Permintaan (peringkat)

Dari model, faktor paling berpengaruh ke jumlah sewa:

| Peringkat | Faktor | Bobot |
|---|---|---|
| 1 | Suhu | 39% |
| 2 | Jam (pola harian) | 31% |
| 3 | Sinar matahari | 6% |
| 4 | Kelembapan | 6% |
| 5 | Hujan | 6% |

**Kesimpulan:** Suhu + jam = **70%** penentu. Sisanya cuaca lain. Bisnis cukup
pantau 2 hal ini untuk perkiraan kasar harian.

---

## Seberapa Akurat Prediksinya?

Model bisa menebak jumlah sewa sebelum kejadian, berdasar cuaca + jam.

- Model terbaik (Random Forest): rata-rata meleset **±256 sepeda** per jam.
- Cukup untuk perencanaan stok kasar, **belum** untuk presisi tinggi.
- Bisa diperbaiki dengan data tambahan (jam sebelumnya, event kota, dll).

**Artinya untuk bisnis:** Sudah bisa dipakai untuk keputusan "ramai/sepi" dan
alokasi armada. Belum untuk janji angka pasti ke vendor.

---

## Manfaat Sosial

- **Komuter tak terlantar** — sepeda tersedia pas jam sibuk, terutama pekerja
  berpenghasilan rendah yang andalkan sepeda murah.
- **Hemat biaya operasi** — kurangi armada saat sepi (malam, dingin, hujan) →
  anggaran bisa dialihkan ke perluasan layanan.
- **Dasar kebijakan kota** — data jam puncak & musim jadi bukti untuk perpanjang
  jam layanan atau tambah stasiun.

---

## File Terkait

| File | Isi |
|---|---|
| `outputs/plots/business_summary.png` | Dashboard 4 grafik di atas |
| `outputs/metrics.csv` | Akurasi tiap model |
| `README.md` | Detail teknis pipeline |
