# train_intent_embeddings.py
from qdrant_client import QdrantClient, models as qm
from sentence_transformers import SentenceTransformer
import pandas as pd
import os
import uuid

# ==================== SETUP DAN LOADING DATA ====================
qdrant = QdrantClient(host="localhost", port=6333)
encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

INTENT_COLLECTION = "intents"

def load_training_data():
    data_frames = []
    if os.path.exists("feedback_log.csv"):
        fb = pd.read_csv("feedback_log.csv", on_bad_lines='skip', dtype=str)
        fb.rename(columns={"user_input": "text", "corrected_intent": "intent"}, inplace=True)
        fb = fb[fb["intent"].notnull() & (fb["intent"].str.lower() != "unknown")]
        if not fb.empty:
            data_frames.append(fb[["text", "intent"]])

    if not data_frames:
        print("⚠️ Tidak ada data intent atau feedback ditemukan.")
        return pd.DataFrame(columns=["text", "intent"])

    df = pd.concat(data_frames, ignore_index=True)
    df.drop_duplicates(subset=["text"], inplace=True)
    df = df.reset_index(drop=True)
    print(f"📊 Total data pelatihan intent: {len(df)}")
    return df

def ensure_collection_exists():
    try:
        if not qdrant.collection_exists(collection_name=INTENT_COLLECTION):
            print(f"📦 Membuat koleksi '{INTENT_COLLECTION}' baru...")
            qdrant.create_collection(
                collection_name=INTENT_COLLECTION,
                vectors_config=qm.VectorParams(size=384, distance=qm.Distance.COSINE)
            )
            print("✅ Koleksi dibuat.")
        else:
            print(f"🔁 Koleksi '{INTENT_COLLECTION}' sudah ada → akan menambahkan / update data.")
    except Exception as e:
        print("‼️ Gagal memastikan koleksi:", e)
        raise

# ==================== UPDATE HASIL EMBEDDING ====================
def update_intent_embeddings(recreate=False):
    df = load_training_data()
    if df.empty:
        return

    if recreate:
        try:
            print("🧹 Menghapus koleksi lama (recreate)...")
            qdrant.delete_collection(collection_name=INTENT_COLLECTION)
        except Exception:
            pass
        qdrant.create_collection(
            collection_name=INTENT_COLLECTION,
            vectors_config=qm.VectorParams(size=384, distance=qm.Distance.COSINE)
        )
        print("📦 Koleksi dibuat ulang.")

    else:
        ensure_collection_exists()

    texts = df["text"].astype(str).tolist()
    intents = df["intent"].astype(str).tolist()

    print("🔁 Meng-encode teks (batch)...")
    vectors = encoder.encode(texts, batch_size=64, show_progress_bar=True)

    if len(vectors) != len(texts):
        raise RuntimeError(f"[ERROR] Jumlah vektor ({len(vectors)}) != jumlah teks ({len(texts)}). "
                           "Periksa input / model encoding.")

    points = []
    for i, (txt, intent, vec) in enumerate(zip(texts, intents, vectors)):
        payload = {"text": txt, "intent": intent}

        pid = str(uuid.uuid4())
        points.append(qm.PointStruct(id=pid, vector=vec.tolist() if hasattr(vec, "tolist") else list(vec), payload=payload))

    batch_size = 256
    for i in range(0, len(points), batch_size):
        batch = points[i:i+batch_size]
        qdrant.upsert(collection_name=INTENT_COLLECTION, points=batch)
        print(f"  → Upserted batch {i}-{i+len(batch)-1}")

    print(f"✅ {len(points)} intent embeddings ditambahkan/diupdate di Qdrant.")

if __name__ == "__main__":
    import sys
    recreate_flag = len(sys.argv) > 1 and sys.argv[1].lower() in ("recreate", "reset")
    update_intent_embeddings(recreate=recreate_flag)
    print("🎯 Pembaruan intent selesai.")