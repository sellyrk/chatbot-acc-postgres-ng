from qdrant_client import QdrantClient
from qdrant_client.http.models import PointStruct
from sentence_transformers import SentenceTransformer
import pandas as pd

# 1. Connect ke Qdrant
client = QdrantClient(host="localhost", port=6333)
from qdrant_client.http import models

client.recreate_collection(
    collection_name="intents",
    vectors_config=models.VectorParams(
        size=384,  # dimensi embedding dari model MiniLM
        distance=models.Distance.COSINE
    )
)

# 2. Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

df = pd.read_csv("D:\KULIAH\Projek TOG\llm 3\data_intent.csv")  # harus ada kolom "text" dan "label"
texts = df["text"].tolist()
labels = df["intent"].tolist()

# 4. Convert ke embedding
vectors = model.encode(texts).tolist()

# 5. Insert ke Qdrant
points = [
    PointStruct(
        id=i,
        vector=vectors[i],
        payload={"text": texts[i], "intent": labels[i]}
    )
    for i in range(len(texts))]

client.upsert(collection_name="intents", points=points)