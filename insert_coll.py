from qdrant_client import QdrantClient
from qdrant_client.http.models import PointStruct
from sentence_transformers import SentenceTransformer
import pandas as pd
from qdrant_client.http import models as qm

# ===================== INSERT INTENTS =====================
client = QdrantClient(host="localhost", port=6333)
model = SentenceTransformer("all-MiniLM-L6-v2")

df = pd.read_csv("D:\KULIAH\Projek TOG\chatbot-accounting-postgresql\data_intent.csv")
texts = df["text"].tolist()
labels = df["intent"].tolist()

vectors = model.encode(texts).tolist()

points = [
    PointStruct(
        id=i,
        vector=vectors[i],
        payload={"text": texts[i], "intent": labels[i]})
    for i in range(len(texts))]

client.upsert(collection_name="intents", points=points)
print(f"✅ Sukses menambahkan {len(points)} entri ke collection 'intents'")

# ===================== INSERT DICT_USER =====================
df = pd.read_csv(r"D:\KULIAH\Projek TOG\chatbot-accounting-postgresql\kamus_semantik.csv", sep= ";")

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
            "term": term.strip()}
        points.append(qm.PointStruct(id=len(points)+1, vector=vector, payload=payload))

client.upsert(collection_name="dict_user", points=points)
print(f"✅ Sukses menambahkan {len(points)} entri ke collection 'dict_user'")
