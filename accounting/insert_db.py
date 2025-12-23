import psycopg2
from qdrant_client import QdrantClient

# --- Koneksi ke PostgreSQL ---
conn = psycopg2.connect(
    dbname="bot_db",
    user="postgres",
    password="postgres123",
    host="localhost",
    port="6432"
)
cur = conn.cursor()

# --- Recreate tabel ---
cur.execute("DROP TABLE IF EXISTS transactions CASCADE;")
cur.execute("""
    CREATE TABLE transactions (
        id BIGINT PRIMARY KEY,
        tanggal DATE,
        periode TEXT,
        deskripsi TEXT,
        debit NUMERIC,
        kredit NUMERIC,
        jenis_akun TEXT,
        sub_kategori TEXT
    );
""")

conn.commit()
print("✅ Tables recreated successfully")

# --- Koneksi ke Qdrant ---
qdrant = QdrantClient(host="localhost", port=6333)

# === Helper function ===
def sync_collection(collection_name, insert_sql, columns):
    offset = None
    total = 0
    print(f"\n📦 Syncing {collection_name}...")

    while True:
        points, next_page = qdrant.scroll(
            collection_name=collection_name,
            with_payload=True,
            with_vectors=False,
            limit=200,
            offset=offset
        )

        if not points:
            break

        batch = []
        for p in points:
            payload = p.payload or {}
            row = tuple(payload.get(col, None) for col in columns)
            # Gunakan ID Qdrant sebagai PRIMARY KEY
            batch.append((p.id, *row))

        if batch:
            cur.executemany(insert_sql, batch)
            conn.commit()
            total += len(batch)
            print(f"  → Inserted {len(batch)} records (total {total})")

        if next_page is None:
            break
        offset = next_page

    print(f"✅ Done syncing {collection_name}: {total} rows inserted.")


# === SYNC: TRANSACTIONS ===
sync_collection(
    "transactions",
    """INSERT INTO transactions (id, tanggal, periode, deskripsi, debit, kredit, jenis_akun, sub_kategori)
       VALUES (%s,%s,%s,%s,%s,%s,%s,%s)""",
    ["Tanggal", "Periode", "Deskripsi", "Debit", "Kredit", "Jenis_Akun", "Sub_Kategori"]
)

cur.close()
conn.close()
print("\n✅ Semua koleksi berhasil disinkronkan ke PostgreSQL.")