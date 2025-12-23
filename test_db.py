import psycopg2
from qdrant_client import QdrantClient
from qdrant_client.http.models import PointStruct
from sentence_transformers import SentenceTransformer

conn = psycopg2.connect(
    dbname="bot_db",
    user="postgres",
    password="postgres123",
    host="localhost",
    port="6432"
)
cur = conn.cursor()

qdrant = QdrantClient(host="localhost", port=6333)
model = SentenceTransformer("all-MiniLM-L6-v2")

query = "biaya pengeluaran tagihan"
query_vector = model.encode(query).tolist()

hits = qdrant.search(
    collection_name="intents",
    query_vector=query_vector,
    limit=3
)

for hit in hits:
    print("Score:", hit.score)
    print("ID:", hit.id)
    print("Payload:", hit.payload)

text = "berapa total pengeluaran membeli alat tulis kantor?"
intent = "query"

cur.execute("""
    INSERT INTO intents (text, intent) VALUES (%s, %s) RETURNING id;
""", (text, intent))
new_id = cur.fetchone()[0]
conn.commit()

vector = model.encode(text).tolist()
qdrant.upsert(
    collection_name="intents",
    points=[
        PointStruct(
            id=new_id,  
            vector=vector,
            payload={"text": text, "intent": intent}
        )
    ]
)

