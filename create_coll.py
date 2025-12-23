from qdrant_client import QdrantClient
from qdrant_client.http import models as rest

# Connect ke Qdrant (bisa lokal atau cloud)
client = QdrantClient(
    url="http://localhost:6333",  # default port qdrant
)

# === Collection untuk Intents ===
client.recreate_collection(
    collection_name="intents",
    vectors_config=rest.VectorParams(
        size=384,  # sesuaikan dengan dimensi embedding model
        distance=rest.Distance.COSINE
    ),)

# === Collection untuk Transactions ===
client.recreate_collection(
    collection_name="transactions",
    vectors_config=rest.VectorParams(
        size=384,  # sama, embedding dimension
        distance=rest.Distance.COSINE
    ),)

client.recreate_collection(
    collection_name="dict_user",
    vectors_config=rest.VectorParams(
        size=384,  # sama, embedding dimension
        distance=rest.Distance.COSINE
    ),)
print("✅ Collections berhasil dibuat!")