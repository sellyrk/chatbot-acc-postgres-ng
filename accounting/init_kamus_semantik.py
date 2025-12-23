import pandas as pd
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm
from sentence_transformers import SentenceTransformer

# ===== Konfigurasi =====
QDRANT_HOST = "http://localhost:6333"
COLLECTION = "dict_user"

model = SentenceTransformer("sentence-transformers/paraphrase-MiniLM-L6-v2")
client = QdrantClient(QDRANT_HOST)

# ===== Load Kamus =====
df = pd.read_csv(r"D:\KULIAH\Projek TOG\llm 3\kamus_semantik.csv", sep= ";")

# ===== Buat Collection di Qdrant =====
client.recreate_collection(
    collection_name=COLLECTION,
    vectors_config=qm.VectorParams(size=384, distance=qm.Distance.COSINE))

# ===== Insert ke Qdrant =====
points = []
for i, row in df.iterrows():
    keyword = row["keyword"]
    synonyms = str(row.get("sinonim", "")).split(",")
    all_terms = [keyword] + synonyms
    for term in all_terms:
        vector = model.encode(term.strip()).tolist()
        payload = {
            "keyword": keyword,
            "jenis_akun": row["jenis_akun"],
            "sub_kategori": row["sub_kategori"],
            "term": term.strip()
        }
        points.append(qm.PointStruct(id=len(points)+1, vector=vector, payload=payload))

client.upsert(collection_name=COLLECTION, points=points)
print(f"✅ Sukses menambahkan {len(points)} entri ke collection '{COLLECTION}'")
