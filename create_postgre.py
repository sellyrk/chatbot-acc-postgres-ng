import psycopg2
import pandas as pd

# Sesuaikan nama CSV yang paling benar
DF_PATH = "D:\KULIAH\Projek TOG\chatbot-accounting-postgresql\data_transaksi.csv"

df = pd.read_csv(DF_PATH)

conn = psycopg2.connect(
    dbname="bot_db",
    user="postgres",
    password="postgres123",
    host="localhost",
    port="6432"
)
cur = conn.cursor()

print("🔄 Menghapus tabel transactions...")
cur.execute("DROP TABLE IF EXISTS transactions CASCADE;")

cur.execute("""
    CREATE TABLE transactions (
        id BIGSERIAL PRIMARY KEY,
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

print("📥 Memasukkan data dari CSV...")

for idx, row in df.iterrows():
    cur.execute("""
        INSERT INTO transactions (tanggal, periode, deskripsi, debit, kredit, jenis_akun, sub_kategori)
        VALUES (%s,%s,%s,%s,%s,%s,%s)
    """, (
        row["Tanggal"],
        row["Periode"],
        row["Deskripsi"],
        row["Debit"],
        row["Kredit"],
        row["Jenis_Akun"],
        row["Sub_Kategori"]
    ))

conn.commit()
print(f"✅ Selesai! {len(df)} transaksi berhasil dimasukkan.")

cur.close()
conn.close()