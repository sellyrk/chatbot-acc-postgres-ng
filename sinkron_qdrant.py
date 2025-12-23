from qdrant_client import QdrantClient, models as qm
from sentence_transformers import SentenceTransformer
import psycopg2
import pandas as pd

# ==================== SETUP KONEKSI ====================
PG_CONN = psycopg2.connect(
    host="localhost",
    port="6432",
    dbname="bot_db",
    user="postgres",
    password="postgres123"
)
qdrant = QdrantClient(host="localhost", port=6333)
encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# ==================== MEMBUAT ULANG KONEKSI ====================
def recreate_qdrant_collection():
    """
    Hapus dan buat ulang koleksi 'transactions' di Qdrant.
    Tujuannya agar tidak ada duplikasi atau embedding lama
    dengan tahun yang salah.
    """
    print("🧹 Menghapus koleksi lama (jika ada)...")
    try:
        qdrant.delete_collection(collection_name="transactions")
    except Exception:
        pass

    print("📦 Membuat ulang koleksi Qdrant...")
    qdrant.recreate_collection(
        collection_name="transactions",
        vectors_config=qm.VectorParams(size=384, distance=qm.Distance.COSINE)
    )
    print("✅ Koleksi baru siap digunakan.\n")

# ==================== SINKRONISASI DATA QDRANT KE POSTGRESQL ====================
def sync_transactions():
    print("🔄 Sinkronisasi data transaksi ke Qdrant...")

    query = """
        SELECT id, tanggal, periode, deskripsi, debit, kredit, jenis_akun, sub_kategori
        FROM transactions;
    """
    df = pd.read_sql(query, PG_CONN)

    if df.empty:
        print("⚠️ Tidak ada data transaksi untuk disinkronkan.")
        return

    points = []
    for _, row in df.iterrows():
        tanggal_str = str(row["tanggal"])
        periode_str = str(row["periode"])
        tahun = tanggal_str[:4]
        deskripsi_enriched = f"{row['deskripsi']} (Transaksi tahun {tahun})"

        vector = encoder.encode(deskripsi_enriched).tolist()
        payload = {
            "pg_id": int(row["id"]),
            "Tanggal": tanggal_str,
            "Periode": periode_str,
            "Deskripsi": row["deskripsi"],
            "Debit": float(row["debit"] or 0),
            "Kredit": float(row["kredit"] or 0),
            "Jenis_Akun": row["jenis_akun"],
            "Sub_Kategori": row["sub_kategori"],
        }

        points.append(qm.PointStruct(id=row["id"], vector=vector, payload=payload))

    qdrant.upsert(collection_name="transactions", points=points)

    print(f"✅ Sinkronisasi selesai — {len(points)} data berhasil diperbarui.")
    print(f"📊 Total data di Qdrant:", qdrant.count(collection_name="transactions").count)

# ==================== EKSEKUSI UTAMA ====================
if __name__ == "__main__":
    print("🚀 Mulai sinkronisasi koleksi 'transactions' ke Qdrant...\n")
    recreate_qdrant_collection()
    sync_transactions()
    print("\n✅ Semua sinkronisasi selesai tanpa error!")
