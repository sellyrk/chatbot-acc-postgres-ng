
---

```markdown
# 💬 Accounting Chatbot with PostgreSQL + Qdrant

> Chatbot asisten keuangan yang dapat mencatat dan menganalisis transaksi dengan bahasa dan prompt yang natural dengan **PostgreSQL**, **Qdrant Vector Search**, dan **Python**.

---

## 🚀 Overview

Chatbot berikut dapat otomatis mencatat dan melihat transaksi, hingga memberikan ringkasan keuangan terkait keuangan yang ada, contoh promptnya seperti:

- “Catat, tagihan listrik kantor 200 ribu 3 November 2025”  
- “Lihat rincian pengeluaran listrik bulan Oktober 2025”  
- “Berapa total pendapatan jasa tahun ini?”

Dalam sistem ini, ada beberapa komponen yang digunakan yaitu:
- **PostgreSQL** untuk penyimpanan database 
- **Qdrant Vector DB** untuk embedding dan vektor database 
- **Local intent classification** (CSV untuk pembelajaran awal)
- **Feedback loop** (CSV untuk loop pembelajaran)

---

## 🧠 Diagram Alur Proyek

```
<img width="4668" height="2848" alt="image" src="https://github.com/user-attachments/assets/6cb91be0-d4c4-4465-84ba-acb0891db501" />

┌─────────────────────────────┐
│   User Query (Natural Text) │
└──────────────┬──────────────┘
│
▼
┌─────────────────────────────┐
│ Intent Detection (Qdrant)   │ ← from `train_intent_embeddings.py`
│ + Semantic Lookup (Kamus)   │ ← from `kamus_semantik.csv`
└──────────────┬──────────────┘
│
▼
┌─────────────────────────────┐
│ Pipeline Controller          │ ← `pipeline_improved.py`
│ Handles: query / catat / show_detail / query_total │
└──────────────┬──────────────┘
│
▼
┌─────────────────────────────┐
│ PostgreSQL Database          │ ← via `test_postgre.py`
│ Stores all transactions      │
└──────────────┬──────────────┘
│
▼
┌─────────────────────────────┐
│ Feedback & Learning Loop     │ ← `feedback_log.csv`
└─────────────────────────────┘

```

---

## 🗂️ Struktur Proyek

```

chatbot-accounting-postgresql/
│
├── pipeline_improved.py         # Pipeline chatbot utama dan menghandle respon
├── train_intent_embeddings.py   # Train dan embedding intent ke qdrant
├── sinkron_qdrant.py            # Sinkronisasi intents dari CSV ke Qdrant
├── create_coll.py               # Membuat qdrant collection (setup) intents awal dan semantik dict_user
├── insert_coll.py               # Memasukkan intents awal dan dan semantik dict_user ke collection
│
├── data_intent.csv              # Data training intent awal (sampel)
├── kamus_semantik.csv           # Kamus semantik (kategori → jenis akun)
├── feedback_log.csv             # Feedback log (CSV) untuk loop pembelajaran intents
├── data_transaksi_fix.csv       # Database transaksi awal 
│
├── test_postgre.py              # Tes koneksi ke PostgreSQL
├── requirements.txt             # Python dependencies
└── docker-compose.yaml          # Kontainer untuk Qdrant + PostgreSQL 

````

---

## ⚙️ Instruksi awal setup

### 1. Clone repository
```bash
git clone https://labs.tog.co.id/sby/internship/accounting.git
cd chatbot-accounting-postgresql
````

### 2. Install requirements

```bash
pip install -r requirements.txt
```

### 3. Jalankan PostgreSQL dan Qdrant melalui Docker

Jalankan juga dengan membuka Docker

```bash
docker-compose up -d
```

### 4. Inisialisasi koleksi Qdrant 

```bash
python create_coll.py
python insert_coll.py
python sinkron_qdrant.py
```

### 5. Jalankan chatbot

```bash
python pipeline_improved.py
```

### 6. (Opsional) Jalankan loop feedback jika tidak terautomasi dalam pipeline_improved.py

```bash
python train_intent_embeddings.py
```

---

## 💡 Contoh interaksi antara bot dan user

| User Input                                                 | Bot Response                                                   |
| ---------------------------------------------------------- | -------------------------------------------------------------- |
| `catat, tagihan listrik kantor 225 ribu 23 Oktober 2025`   | ✅ Transaksi disimpan (Beban → Listrik): Tagihan listrik kantor |
| `lihat rincian pengeluaran listrik bulan Oktober 2025`     | 📋 Daftar transaksi Listrik (Oktober 2025)...                  |
| `berapa total pengeluaran bulan ini?`                      | 📊 Total Beban (Oktober 2025): Rp 876.000                      |
| `catat, pendapatan jasa konsultasi 2 juta 31 Oktober 2025` | ✅ Transaksi disimpan (Pendapatan → Penjualan): Jasa konsultasi |

---

## 🔁 Feedback learning loop

Setiap interaksi atau prompt user akan disimpan ke dalam **`feedback_log.csv`**, dimana ini meliputi:

* `query`
* `predicted_intent`
* `corrected_intent`

Tapi ini juga dapat direview ulang dan diperbaiki manual apabila masih terdapat kesalahan dalam predicted_intent, dengan memperbaikinya di corrected_intent, ini juga berlaku apabila ingin menambah prompt baru ke dalam chatbot lalu menjalankan ulang seperti ini:

```bash
python train_intent_embeddings.py
python sinkron_qdrant.py
```

Ini memastikan chatbot terus meningkatkan akurasi dan pemahamannya.

---

## 🧰 Requirements

* Python ≥ 3.8
* PostgreSQL ≥ 13
* Qdrant ≥ 1.5
* Docker (optional for container setup)

---

## 🧭 Author

**Selly Rizkiyah**

💼 AI Accounting Assistant Project | PT Triple One Global - Surabaya | UPN Veteran Jawa Timur |

---

```
