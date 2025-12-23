import re
from datetime import datetime, timedelta
from typing import Optional, Dict, Any, Tuple
import psycopg2
import pandas as pd
from typing import Any
from decimal import Decimal
import csv, os
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm
from rapidfuzz import fuzz, process
from dotenv import load_dotenv

# ===================== KONFIG =====================
try:
    from groq import Groq
except Exception:
    Groq = None 

PG_HOST = "localhost"
PG_PORT = "6432"
PG_DB = "sistem_keuangan"
PG_USER = "postgres"
PG_PASS = "postgres123"

PG_TABLE = "transactions"  

QDRANT_HOST = "localhost"
QDRANT_PORT = 6333  
TX_COLLECTION = "transactions"
INTENTS_COLLECTION = "intents"
DICT_USER = "dict_user"

SEMANTIC_SCORE_THRESHOLD = 0.60  
LEXICAL_BOOST_THRESHOLD = 85     
FUZZY_LOCAL_THRESHOLD = 75       
INTENT_CONFIDENCE_THRESHOLD = 0.7

EMB_MODEL = "sentence-transformers/paraphrase-MiniLM-L6-v2" 
encoder = SentenceTransformer(EMB_MODEL)

load_dotenv("api.env")
GROQ_API_KEY = os.getenv("GROQ_API_KEY") 
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct" 
groq_client = None

if GROQ_API_KEY and Groq:
    try:
        groq_client = Groq(api_key=GROQ_API_KEY)
    except Exception as e:
        groq_client = None

qdrant_client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)

# ==================== EMBEDDING & INTENT DETECTION ====================
def embed_text(text: str):
    """
    Ubah teks menjadi embedding vektor (list float) agar bisa dikirim ke Qdrant.
    """
    if not text or not isinstance(text, str):
        return [0.0] * encoder.get_sentence_embedding_dimension()
    return encoder.encode(text).tolist()

def detect_intent(text: str):
    """
    Mendeteksi intent pengguna berdasarkan hasil embedding dari Qdrant saja.
    Tidak memakai fallback manual (regex).
    """
    text = (text or "").lower().strip()
    print(f"[DEBUG] Detect intent input: {text}")

    try:
        result = qdrant_client.search(
            collection_name=INTENTS_COLLECTION,
            query_vector=embed_text(text),
            limit=3, 
            with_payload=True)

        if isinstance(result, tuple):
            result = result[0]
        if not result or len(result) == 0:
            print("[DEBUG] Tidak ada hasil dari Qdrant.")
            return "unknown"

        top_score = result[0].score
        top_intent = result[0].payload.get("intent", "unknown")
        print(f"[DEBUG] Top score: {top_score:.3f} | Intent: {top_intent}")

        # Tingkat keyakinan tinggi
        if top_score >= SEMANTIC_SCORE_THRESHOLD:
            print("[DEBUG] Intent from Qdrant (high confidence)")
            return top_intent

        # Tingkat keyakinan sedang (masih diterima)
        elif top_score >= 0.30:
            print("[DEBUG] Intent from Qdrant (medium confidence)")
            return top_intent

        # Skor rendah (tidak yakin) 
        else:
            print("[DEBUG] Confidence rendah, fallback ke 'intents'...")
            fallback = qdrant_client.search(
                collection_name="intents",
                query_vector=embed_text(text),
                limit=3,
                with_payload=True)

            if isinstance(fallback, tuple):
                fallback = fallback[0]
            if not fallback or len(fallback) == 0:
                print("[DEBUG] Tidak ada hasil dari intents (fallback).")
                return "unknown"

            fb_score = fallback[0].score
            fb_intent = fallback[0].payload.get("intent", "unknown")
            print(f"[DEBUG] Top score (fallback): {fb_score:.3f} | Intent: {fb_intent}")

            if fb_score >= 0.30:
                print("[DEBUG] Intent from intents (fallback used)")
                return fb_intent
            else:
                print("[DEBUG] Intent unknown (even fallback low)")
                return "unknown"

    except Exception as e:
        print(f"⚠️ Qdrant intent lookup failed: {e}")
        return "unknown"

# ==================== MUAT KANDIDAT LOKAL DARI QDRANT ====================
_local_keyword_list = None

def _load_local_keyword_list() -> list:
    """Ambil semua keyword dan term dari Qdrant dict_user."""
    global _local_keyword_list
    if _local_keyword_list is not None:
        return _local_keyword_list

    try:
        resp, next_page = qdrant_client.scroll(
            collection_name=DICT_USER,
            limit=2000,
            with_payload=True)

        points_iter = getattr(resp, "points", resp)
        print(f"[DEBUG] Scroll response: {len(points_iter)} points loaded")

        terms = set()
        for p in points_iter:
            pl = p.payload or {}
            term = (pl.get("term") or "").lower()
            keyword = (pl.get("keyword") or "").lower()
            if term:
                terms.add(term)
            if keyword:
                terms.add(keyword)

        _local_keyword_list = sorted(terms)

        if _local_keyword_list:
            print(f"[DEBUG] Muat {_local_keyword_list[:10]}... (+{len(_local_keyword_list)-10 if len(_local_keyword_list)>10 else 0} more) dari Qdrant.")
        else:
            print("[DEBUG] Tidak ada keyword yang dimuat dari Qdrant.")

        return _local_keyword_list
    except Exception as e:
        print("⚠️ Gagal load keyword list dari Qdrant:", e)

        fallback = ["gaji", "listrik", "transport", "makan", "laptop", "tanah", "utang", "jual", "bunga bank", "investasi", "ojek", "gojek", "grab"]
        _local_keyword_list = fallback
        print("[DEBUG] Menggunakan fallback local keywords:", fallback)
        return _local_keyword_list

# ==================== DATABASE HELPER ====================
def pg_conn():
    """Create a new psycopg2 connection (context manager friendly)."""
    return psycopg2.connect(
        host=PG_HOST,
        port=PG_PORT,
        dbname=PG_DB,
        user=PG_USER,
        password=PG_PASS)
print("Berhasil konek ke PostgreSQL!")

def lookup_ids(jenis_akun: str, sub_kategori: str) -> Tuple[int, int]:
    """
    Ambil id_akun dan id_sub berdasarkan nama kategori.
    Wajib agar INSERT ke transactions valid (FK).
    """
    conn = pg_conn()
    cur = conn.cursor()

    # Lookup id_akun
    cur.execute("SELECT id_akun FROM accounts WHERE jenis_akun = %s LIMIT 1;", (jenis_akun,))
    row_akun = cur.fetchone()
    id_akun = row_akun[0] if row_akun else None

    # Lookup id_sub
    cur.execute("SELECT id_sub FROM sub_accounts WHERE sub_kategori = %s LIMIT 1;", (sub_kategori,))
    row_sub = cur.fetchone()
    id_sub = row_sub[0] if row_sub else None

    cur.close()
    conn.close()
    return id_akun, id_sub

def get_latest_year_from_db() -> str:
    conn = pg_conn()
    if not conn:
        return str(datetime.now().year)
    cur = conn.cursor()
    cur.execute(f"SELECT MAX(LEFT(periode, 4)) AS latest_year FROM {PG_TABLE}")
    row = cur.fetchone()
    cur.close()
    conn.close()
    return row["latest_year"] if row and row["latest_year"] else str(datetime.now().year)

# ==================== SEMANTIC & TYPO HANDLER ====================
def correct_typo(input_text: str, candidate_list: list[str], threshold: int = FUZZY_LOCAL_THRESHOLD) -> str:
    """Perbaiki typo berdasarkan kemiripan string (rapidfuzz)."""
    if not candidate_list:
        return input_text
    best = process.extractOne(input_text, candidate_list, scorer=fuzz.partial_ratio)
    if not best:
        return input_text
    best_match, score, _ = best
    return best_match if score >= threshold else input_text

def semantic_lookup(text: str) -> Dict[str, Optional[str]]:
    """
    Cari kecocokan semantik dari Qdrant dict_user.
    Logika:
    1) search top-k dari Qdrant (dengan payload)
    2) jika ada hit dengan score >= SEMANTIC_SCORE_THRESHOLD -> terima
    3) jika skor sedikit di bawah threshold tapi lexical match (term/keyword) kuat -> terima
    4) fallback: fuzzy match ke keyword list lokal
    """
    t = text.strip()
    if not t:
        return {"jenis_akun": None, "sub_kategori": None}

    try:
        q_vec = encoder.encode(t).tolist()
        hits = qdrant_client.search(collection_name=DICT_USER, query_vector=q_vec, limit=6, with_payload=True)
    except Exception as e:
        print("⚠️ Gagal mencari di Qdrant:", e)
        hits = []

    if hits:
        hits_sorted = sorted(hits, key=lambda h: getattr(h, "score", 0), reverse=True)
        best = hits_sorted[0]
        best_score = getattr(best, "score", 0) or 0.0

        if best_score >= SEMANTIC_SCORE_THRESHOLD:
            payload = best.payload or {}
            print(f"[DEBUG] Qdrant semantic accept: term='{payload.get('term')}' keyword='{payload.get('keyword')}' score={best_score:.3f}")
            return {"jenis_akun": payload.get("jenis_akun"), "sub_kategori": payload.get("sub_kategori")}

        lexical_candidates = []
        for h in hits_sorted:
            pl = h.payload or {}
            term = (pl.get("term") or "").lower()
            keyword = (pl.get("keyword") or "").lower()
            p_score = getattr(h, "score", 0) or 0.0
            lex_score_term = fuzz.partial_ratio(t.lower(), term) if term else 0
            lex_score_key = fuzz.partial_ratio(t.lower(), keyword) if keyword else 0
            max_lex = max(lex_score_term, lex_score_key)
            lexical_candidates.append((h, p_score, max_lex, term, keyword))

        lexical_candidates_sorted = sorted(lexical_candidates, key=lambda x: (x[2], x[1]), reverse=True)
        top_lex = lexical_candidates_sorted[0]
        if top_lex[2] >= LEXICAL_BOOST_THRESHOLD:
            h, p_score, lex_score, term, keyword = top_lex
            pl = h.payload or {}
            print(f"[DEBUG] Qdrant lexical boost accept: term='{term}' keyword='{keyword}' lex={lex_score} score={p_score:.3f}")
            return {"jenis_akun": pl.get("jenis_akun"), "sub_kategori": pl.get("sub_kategori")}

    local_list = _load_local_keyword_list()
    if local_list:
        fuzzy = process.extractOne(t.lower(), local_list, scorer=fuzz.partial_ratio)
        if fuzzy:
            best_match, score, _ = fuzzy
            if score >= FUZZY_LOCAL_THRESHOLD:
                small = qdrant_client.search(collection_name=DICT_USER, query_vector=encoder.encode(best_match).tolist(), limit=3, with_payload=True)
                if small:
                    pl = small[0].payload or {}
                    jenis_akun = pl.get("jenis_akun") or detect_jenis_akun(best_match)
                    sub_kategori = pl.get("sub_kategori") or best_match.capitalize()
                    print(f"[DEBUG] Fuzzy local accept: {best_match} → {sub_kategori} ({jenis_akun}) [{score}]")
                    return {"jenis_akun": jenis_akun, "sub_kategori": sub_kategori}

    print(f"[DEBUG] No semantic match for: '{text}'")
    return {"jenis_akun": None, "sub_kategori": None}

# ==================== VALIDASI & PARSING INPUT ====================
def parse_amount(text: str) -> int:
    t = text.lower().replace(".", "").replace(",", "").replace("rp", "").strip()
    if m := re.search(r"(\d+)\s*juta", t): return int(m.group(1)) * 1_000_000
    if m := re.search(r"(\d+)\s*(ribu|rb|k)", t): return int(m.group(1)) * 1_000
    if nums := re.findall(r"\d+", t): return int(nums[-1])
    return 0

def extract_description(text: str) -> str:
    t = text.lower()
    bulan = ["januari","februari","maret","april","mei","juni","juli","agustus",
             "september","oktober","november","desember"]
    for b in bulan:
        t = re.sub(rf"\b{b}\b", "", t)
    t = re.sub(r"(catat|tolong|saya|aku|mohon)\s*", "", t)
    t = re.sub(r"\b\d[\d\.,]*\b", "", t)
    t = re.sub(r"(ribu|rb|juta|jt|rp)", "", t)
    t = re.sub(r"^[,.;:\s]+", "", t)
    t = re.sub(r"\s{2,}", " ", t)
    return re.sub(r"\s+", " ", t).strip().capitalize()

MONTH_MAP = {
    'januari': 1, 'februari': 2, 'maret': 3, 'april': 4, 'mei': 5, 'juni': 6,
    'juli': 7, 'agustus': 8, 'september': 9, 'oktober': 10, 'november': 11, 'desember': 12}

def extract_date_from_text(text):
    """
    Ekstrak tanggal dari teks bahasa alami seperti:
    '01 oktober 2023' → 2023-10-01
    """
    text = text.lower().strip()
    match = re.search(r'(\d{1,2})[\/\-](\d{1,2})[\/\-](\d{2,4})', text)
    if match:
        d, m, y = match.groups()
        return datetime(int(y), int(m), int(d)).date()
    match = re.search(r'(\d{1,2})\s+([a-z]+)\s+(\d{4})', text)
    if match:
        d, month_name, y = match.groups()
        m = MONTH_MAP.get(month_name.lower())
        if m:
            return datetime(int(y), m, int(d)).date()
    return datetime.now().date()

def validate_and_parse_catat(user_text: str):
    amt = parse_amount(user_text)
    if amt <= 0:
        return False, "Nominal tidak terdeteksi.", None
    desc = extract_description(user_text)
    if len(desc) < 5:
        return False, "Deskripsi kurang jelas.", None
    tanggal_dt = extract_date_from_text(user_text)
    if tanggal_dt:
        tanggal = tanggal_dt.strftime("%Y-%m-%d")
    else:
        tanggal = datetime.now().strftime("%Y-%m-%d")
    print(f"[DEBUG] Parsed date: {tanggal}")
    return True, "", {"Deskripsi": desc, "amount": amt, "Tanggal": tanggal}

# ==================== DETEKSI AKUN ====================
def detect_jenis_akun(text: str) -> str:
    """
    Deteksi jenis akun (Aset/Beban/Pendapatan/Kewajiban).
    Prioritas: Qdrant dict_user -> fallback rule-based.
    """
    t = (text or "").lower().strip()
    try:
        vec = encoder.encode(t).tolist()
        results = qdrant_client.search(collection_name=DICT_USER, query_vector=vec, limit=1, with_payload=True)
        if isinstance(results, tuple):
            results = results[0]
        if results and len(results) > 0:
            top = results[0]
            score = getattr(top, "score", 0.0) or 0.0
            payload = top.payload or {}
            jenis = payload.get("jenis_akun") or payload.get("Jenis_Akun")
            if score >= 0.7 and jenis:
                print(f"[DEBUG] Qdrant detect_jenis_akun -> {jenis} (score={score:.3f})")
                return jenis
    except Exception as e:
        print("⚠ Qdrant detect_jenis_akun error:", e)

    if any(k in t for k in ["aset", "tanah", "peralatan", "saham", "komputer", "laptop", "investasi", "kas"]): return "Aset"
    if any(k in t for k in ["gaji", "makan", "transport", "bbm", "listrik", "belanja", "tagihan"]): return "Beban"
    if any(k in t for k in ["jual", "pendapatan", "bonus", "bunga", "jasa", "penjualan"]): return "Pendapatan"
    if any(k in t for k in ["utang", "kewajiban", "pajak", "bpjs", "hutang"]): return "Kewajiban"
    return "Beban"

def detect_sub_kategori(text: str) -> str:
    """
    Deteksi sub-kategori menggunakan dict_user (Qdrant) dulu, lalu fallback rule-based.
    """
    t = (text or "").lower().strip()
    try:
        vec = encoder.encode(t).tolist()
        results = qdrant_client.search(collection_name=DICT_USER, query_vector=vec, limit=1, with_payload=True)
        if isinstance(results, tuple):
            results = results[0]
        if results and len(results) > 0:
            top = results[0]
            score = getattr(top, "score", 0.0) or 0.0
            payload = top.payload or {}
            sub = payload.get("sub_kategori") or payload.get("Sub_Kategori") or payload.get("subkategori")
            if score >= 0.7 and sub:
                print(f"[DEBUG] Qdrant detect_sub_kategori -> {sub} (score={score:.3f})")
                return sub
    except Exception as e:
            print("⚠ Qdrant detect_sub_kategori error:", e)

    if "kas" in t: return "Kas"
    if "tanah" in t or "lahan" in t: return "Tanah"
    if any(k in t for k in ["investasi", "saham", "reksa dana", "deposito"]): return "Saham"
    if any(k in t for k in ["komputer", "laptop", "mesin", "alat"]): return "Peralatan"
    if any(k in t for k in ["gaji", "tunjangan", "bonus"]): return "Gaji"
    if any(k in t for k in ["ojek", "taksi", "grab", "gojek", "angkutan", "bbm", "bensin"]): return "Transportasi"
    if any(k in t for k in ["makan", "minum", "ngopi", "snack", "jajan", "kuliner"]): return "Makan/Minum"
    if any(k in t for k in ["tagihan", "bayaran", "rekening listrik", "pln"]): return "Listrik"
    if any(k in t for k in ["saldo", "setoran", "kas kecil", "uang tunai"]): return "Kas"
    if any(k in t for k in ["pendapatan", "penjualan", "hasil", "komisi", "bonus", "honor"]): return "Penjualan"
    if "bunga" in t: return "Bunga Bank"
    if "jasa" in t: return "Jasa"
    if any(k in t for k in ["utang dagang", "supplier"]): return "Utang Dagang"
    if "utang gaji" in t or "tunggakan" in t: return "Utang Gaji"
    return "Lainnya"

# ==================== QDRANT TRANSAKSI ====================
def upsert_transaction_qdrant(data: dict):
    try:
        vec = encoder.encode(data["Deskripsi"]).tolist()
        payload = {
            "deskripsi": data["Deskripsi"],
            "debit": data.get("Debit", 0),
            "kredit": data.get("Kredit", 0),
            "jenis_akun": data.get("Jenis_Akun", detect_jenis_akun(data["Deskripsi"])),
            "sub_kategori": data.get("Sub_Kategori", detect_sub_kategori(data["Deskripsi"])),
            "tanggal": datetime.now().strftime("%Y-%m-%d")}
        qdrant_client.upsert(
            collection_name=TX_COLLECTION,
            points=[qm.PointStruct(id=int(datetime.now().timestamp()), vector=vec, payload=payload)])
        print("🧠 Sinkron ke Qdrant berhasil.")
    except Exception as e:
        print("⚠️ Gagal upsert ke Qdrant:", e)

def search_transactions(user_query: str, k: int = 5):
    try:
        q_vec = encoder.encode(user_query).tolist()
        hits = qdrant_client.search(collection_name=TX_COLLECTION, query_vector=q_vec, limit=k, with_payload=True)
        return [h.payload for h in hits]
    except Exception as e:
        print("⚠️ Gagal mencari di Qdrant:", e)
        return []

# ==================== PostgreSQL SAVE ====================
training_examples = [
    "apakah pengeluaran bulan ini lebih banyak dari bulan sebelumnya", "bandingkan pengeluaran bulan september dengan bulan agustus",
    "apakah saya lebih boros bulan ini", "bulan apa pengeluaran saya tertinggi",]

def _to_float(val: Any) -> float:
    """Konversi aman ke float. Menerima None, Decimal, int, float, str."""
    if val is None:
        return 0.0
    if isinstance(val, float):
        return val
    if isinstance(val, Decimal):
        return float(val)
    try:
        return float(val)
    except Exception:
        return 0.0

def evaluate_spending_behavior(dashboard: bool = False) -> str:
    """
    Menilai apakah pengeluaran bulan ini (jenis_akun='Beban') lebih besar dr rata2 3 bulan sebelumnya.
    Mengembalikan string feedback.
    """
    conn = pg_conn()
    if not conn:
        return "Tidak bisa mengakses database untuk evaluasi pengeluaran."

    cur = conn.cursor()
    try:
        cur.execute("""
            SELECT DATE_TRUNC('month', t.tanggal) AS month, COALESCE(SUM(t.debit), 0) AS total_debit
                    FROM transactions t JOIN accounts a ON a.id_akun = t.id_akun WHERE a.jenis_akun = 'Beban'
                    GROUP BY 1 ORDER BY 1 DESC LIMIT 4; """)
        rows = cur.fetchall()
    except Exception as e:
        print("⚠️ Error saat query evaluate_spending_behavior:", e)
        cur.close()
        conn.close()
        return "Gagal mengambil data untuk evaluasi pengeluaran."
    cur.close()
    conn.close()

    if not rows or len(rows) < 2:
        return "Data transaksi beban kurang untuk menilai pola pengeluaran."

    amounts = [_to_float(r[1]) for r in rows]

    this_month = amounts[0]
    last_others = amounts[1:]  # 1..n

    if len(last_others) == 0:
        return "Data bulan sebelumnya tidak cukup untuk perbandingan."

    avg_last = sum(last_others) / len(last_others)
    if avg_last == 0:
        if this_month > 0:
            feedback = "💸 Pengeluaran bulan ini meningkat (sebelumnya tidak ada pengeluaran)."
        else:
            feedback = "✅ Tidak ada pengeluaran tercatat baik bulan ini maupun sebelumnya."
    else:
        if this_month > 1.2 * avg_last:
            feedback = "💸 Pengeluaran bulan ini meningkat lebih dari 20% dibanding rata-rata 3 bulan terakhir."
        elif this_month < 0.8 * avg_last:
            feedback = "💰 Pengeluaran bulan ini turun lebih dari 20% dibanding rata-rata 3 bulan terakhir — bagus!"
        else:
            feedback = "✅ Pengeluaran bulan ini masih dalam kisaran normal."
    feedback += f" (Bulan ini: Rp {int(this_month):,} — Rata2 bulan sebelumnya: Rp {int(avg_last):,})"
    if dashboard:
        dashboard_url = "http://localhost:3001/public/dashboard/907e6d15-3bdd-442a-ae76-fe1eda77334f"
        feedback += f"\n\n📊 Lihat detail di dashboard: {dashboard_url}"
    return feedback

def log_feedback(user_input, predicted_intent, corrected_intent="unknown"):
    file_exists = os.path.exists("feedback_log.csv")
    with open("feedback_log.csv", "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["user_input", "predicted_intent", "corrected_intent"])
        writer.writerow([user_input.strip(), predicted_intent.strip(), (corrected_intent or "unknown").strip()])
    print(f"[LOG] Feedback disimpan: {user_input} -> predicted: {predicted_intent} corrected: {corrected_intent}")

def save_transaction_to_postgre(data: Dict[str, Any]):
    conn = pg_conn()
    if not conn:
        return
    cursor = conn.cursor()

    sql = """
    INSERT INTO transactions 
    (tanggal, periode, deskripsi, debit, kredit, id_akun, id_sub, id_user)
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)"""

    now = datetime.now()
    tanggal = data.get("Tanggal", now.strftime("%Y-%m-%d"))
    periode = tanggal[:7]
    deskripsi = data.get("Deskripsi", "-")
    jenis_akun = data.get("Jenis_Akun") or detect_jenis_akun(deskripsi)
    sub_kategori = data.get("Sub_Kategori") or detect_sub_kategori(deskripsi)
    
    id_akun, id_sub = lookup_ids(jenis_akun, sub_kategori)

    if id_akun is None or id_sub is None:
        print("⚠ ID akun/sub tidak ditemukan. Cek tabel accounts & sub_accounts.")
        return "Gagal menyimpan transaksi (kategori tidak dikenali)."

    cursor.execute(sql, (
        tanggal,
        periode,
        deskripsi,
        data.get("Debit", 0),
        data.get("Kredit", 0),
        id_akun,
        id_sub,
        1))
    conn.commit()
    cursor.close()
    conn.close()
    print(f"✅ Transaksi disimpan ({jenis_akun} → {sub_kategori}):", deskripsi)
    upsert_transaction_qdrant({
        "Tanggal": tanggal,
        "Deskripsi": deskripsi,
        "Debit": data.get("Debit", 0),
        "Kredit": data.get("Kredit", 0),
        "Jenis_Akun": jenis_akun,
        "Sub_Kategori": sub_kategori})

    feedback = evaluate_spending_behavior()
    print(feedback)
    return feedback

# ==================== QUERY PostgreSQL ====================
def format_idr(n: int) -> str:
    try:
        n = int(n)
    except:
        n = 0
    return f"Rp {n:,}".replace(",", ".")

def total_by_jenis(jenis: str, period_type: Optional[str] = None, period_val: Optional[str] = None) -> int:
    conn = pg_conn()
    if not conn:
        return 0
    cur = conn.cursor()

    # Rumus saldo
    expr = "COALESCE(SUM(t.debit),0) - COALESCE(SUM(t.kredit),0)"
    if jenis.lower() in ["pendapatan", "kewajiban"]:
        expr = "COALESCE(SUM(t.kredit),0) - COALESCE(SUM(t.debit),0)"

    params = [jenis]
    sql = f"""
        SELECT {expr} AS total
        FROM transactions t
        JOIN accounts a ON a.id_akun = t.id_akun
        WHERE a.jenis_akun = %s
    """

    if period_type == "month" and period_val:
        sql += " AND t.periode = %s"
        params.append(period_val)
    elif period_type == "year" and period_val:
        sql += " AND LEFT(t.periode, 4) = %s"
        params.append(period_val)

    cur.execute(sql, params)
    total = cur.fetchone()[0] or 0

    cur.close()
    conn.close()
    return int(total)

def total_by_subkategori(subkategori: str, period_type: Optional[str] = None, period_val: Optional[str] = None) -> int:
    conn = pg_conn()
    if not conn:
        return 0
    cur = conn.cursor()

    expr = "COALESCE(SUM(t.debit),0) - COALESCE(SUM(t.kredit),0)"
    if any(k in subkategori.lower() for k in ["pendapatan", "penjualan", "bunga", "jasa"]):
        expr = "COALESCE(SUM(t.kredit),0) - COALESCE(SUM(t.debit),0)"

    params = [subkategori]
    sql = f"""
        SELECT {expr} AS total
        FROM transactions t
        JOIN sub_accounts s ON s.id_sub = t.id_sub
        WHERE s.sub_kategori ILIKE %s
    """

    if period_type == "month" and period_val:
        sql += " AND t.periode = %s"
        params.append(period_val)
    elif period_type == "year" and period_val:
        sql += " AND LEFT(t.periode, 4) = %s"
        params.append(period_val)

    cur.execute(sql, params)
    total = cur.fetchone()[0] or 0

    cur.close()
    conn.close()
    return int(total)

# ==================== MAIN PIPELINE HELPERS ====================
def get_transactions_by_jenis(jenis_akun: str, period_type: Optional[str] = None, period_val: Optional[str] = None):
    """
    Ambil daftar transaksi berdasarkan Jenis_Akun.
    Hasil: DataFrame berisi Tanggal, Deskripsi, Debit, Kredit.
    """
    conn = pg_conn()
    if not conn:
        return pd.DataFrame()
    
    cur = conn.cursor()
    params = [jenis_akun]

    query = """
    SELECT 
        t.tanggal,
        t.deskripsi,
        COALESCE(t.debit, 0) AS debit,
        COALESCE(t.kredit, 0) AS kredit
    FROM transactions t
    JOIN accounts a ON a.id_akun = t.id_akun
    WHERE a.jenis_akun = %s"""

    if period_type == "month" and period_val:
        query += " AND periode = %s"
        params.append(period_val)
    elif period_type == "year" and period_val:
        query += " AND LEFT(periode, 4) = %s"
        params.append(period_val)

    print(f"[DEBUG] Query (by jenis): {query} | params={params}")

    cur.execute(query, params)
    rows = cur.fetchall()

    if not rows:
        print("[DEBUG] No rows found.")
        cur.close()
        conn.close()
        return pd.DataFrame(columns=["tanggal", "deskripsi", "debit", "kredit"])
    
    df = pd.DataFrame(rows, columns=["tanggal", "deskripsi", "debit", "kredit"])
    df["debit"] = pd.to_numeric(df["debit"], errors="coerce").fillna(0)
    df["kredit"] = pd.to_numeric(df["kredit"], errors="coerce").fillna(0)

    print("[DEBUG] Sample data (by jenis):")
    print(df.head())
    
    cur.close()
    conn.close()
    return df

def get_transactions_by_subkategori(sub_kategori: str, period_type: Optional[str] = None, period_val: Optional[str] = None):
    """
    Ambil daftar transaksi berdasarkan Sub_Kategori.
    """
    conn = pg_conn()
    if not conn:
        return pd.DataFrame()
    
    cur = conn.cursor()
    params = [sub_kategori]

    query = """
    SELECT 
        t.tanggal,
        t.deskripsi,
        COALESCE(t.debit, 0) AS debit,
        COALESCE(t.kredit, 0) AS kredit
    FROM transactions t
    JOIN sub_accounts s ON s.id_sub = t.id_sub
    WHERE s.sub_kategori = %s"""

    if period_type == "month" and period_val:
        query += " AND periode = %s"
        params.append(period_val)
    elif period_type == "year" and period_val:
        query += " AND LEFT(periode, 4) = %s"
        params.append(period_val)

    print(f"[DEBUG] Query (by subkategori): {query} | params={params}")

    cur.execute(query, params)
    rows = cur.fetchall()

    if not rows:
        print("[DEBUG] No rows found.")
        cur.close()
        conn.close()
        return pd.DataFrame(columns=["tanggal", "deskripsi", "debit", "kredit"])
    
    df = pd.DataFrame(rows, columns=["tanggal", "deskripsi", "debit", "kredit"])
    df["debit"] = pd.to_numeric(df["debit"], errors="coerce").fillna(0)
    df["kredit"] = pd.to_numeric(df["kredit"], errors="coerce").fillna(0)

    print("[DEBUG] Sample data from PostgreSQL (after conversion):")
    print(df.head())
    
    cur.close()
    conn.close()
    return df

def retrieve_context(text: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Ambil konteks waktu dari teks user.
    Mengembalikan (period_type, period_val):
      - ("month", "YYYY-MM")
      - ("year", "YYYY")
      - (None, None) jika tidak ada konteks waktu
    """
    now = datetime.now()
    t = (text or "").lower().strip()

    m_year = re.search(r"tahun (\d{4})", t)
    if m_year:
        return "year", m_year.group(1)

    if "tahun ini" in t:
        return "year", str(now.year)
    if "tahun lalu" in t:
        return "year", str(now.year - 1)

    if "bulan ini" in t:
        return "month", now.strftime("%Y-%m")
    if "bulan lalu" in t:
        prev = now.replace(day=1) - timedelta(days=1)
        return "month", prev.strftime("%Y-%m")
    
    m_month = re.search(r"(?:bulan\s*)?([a-zA-Z]+)\s+(\d{4})", t)
    if m_month:
        month_name = m_month.group(1)
        year = m_month.group(2)
        try:
            month_num = datetime.strptime(month_name[:3], "%b").month
            return "month", f"{year}-{month_num:02d}"
        except Exception:
            pass

    m_iso = re.search(r"(\d{4})[-/](\d{1,2})", t)
    if m_iso:
        year = m_iso.group(1)
        month = int(m_iso.group(2))
        return "month", f"{year}-{month:02d}"
    return None, None

# ==================== HANDLE QUERY ====================
def handle_query(user_input: str, intent: str = "query_total") -> str:
    """Menangani pertanyaan tentang total atau daftar transaksi."""
    t = user_input.lower()
    period_type, period_val = retrieve_context(user_input)
    print(f"[DEBUG] Detected period: {period_type}, {period_val}")

    semantic = semantic_lookup(user_input)
    print(f"[DEBUG] semantic result for query: {semantic}")
    jenis_akun = semantic.get("jenis_akun") or detect_jenis_akun(user_input)
    sub_kategori = semantic.get("sub_kategori") or detect_sub_kategori(user_input)

    t = user_input.lower()
    is_pengeluaran = "pengeluaran" in t
    is_pemasukan = "pemasukan" in t

    if sub_kategori and sub_kategori != "Lainnya":
        jenis_akun = detect_jenis_akun(sub_kategori)

    if is_pengeluaran:
        jenis_akun = "Beban"
    elif is_pemasukan:
        jenis_akun = "Pendapatan"

    if intent == "show_detail":
        print("[DEBUG] Processing show_detail intent...")
        if sub_kategori and sub_kategori != "Lainnya":
            df = get_transactions_by_subkategori(sub_kategori, period_type, period_val)
        else:
            df = get_transactions_by_jenis(jenis_akun, period_type, period_val)

        if df.empty:
            return f"📄 Tidak ada transaksi {sub_kategori or jenis_akun} {('pada ' + period_val) if period_val else ''}."

        df["debit"] = pd.to_numeric(df["debit"], errors="coerce").fillna(0)
        df["kredit"] = pd.to_numeric(df["kredit"], errors="coerce").fillna(0)
        total = df["debit"].sum() if df["debit"].sum() > 0 else df["kredit"].sum()
        hasil = "\n".join([
            f"- {r['tanggal']} | {r['deskripsi']} | Rp {int(r['debit'] if r['debit'] else r['kredit']):,}"
            for _, r in df.iterrows()])

        log_feedback(user_input, intent, intent)
        return f"📋 Daftar transaksi {sub_kategori or jenis_akun}{(' ('+period_val+')') if period_val else ''}:\n{hasil}\n\n🔸 Total semua transaksi: {format_idr(total)}"

    if intent in ["query_total", "query"]:
        print(f"[DEBUG] Processing {intent} intent...")

        if sub_kategori and sub_kategori != "Lainnya":
            total = total_by_subkategori(sub_kategori, period_type, period_val)
        else:
            total = total_by_jenis(jenis_akun, period_type, period_val)
        log_feedback(user_input, intent, intent)
        if total == 0:
            return f"📄 Tidak ditemukan transaksi {sub_kategori or jenis_akun} {('pada ' + period_val) if period_val else ''}."
        if jenis_akun.lower() == "beban":
            feedback_eval = evaluate_spending_behavior()
            return f"📊 Total {sub_kategori or jenis_akun}{(' ('+period_val+')') if period_val else ''}: {format_idr(total)}\n\n💡 {feedback_eval}"    
        return f"📊 Total {sub_kategori or jenis_akun}{(' ('+period_val+')') if period_val else ''}: {format_idr(total)}"

    print("[DEBUG] Fallback triggered — intent tidak cocok atau data kosong.")
    return f"📊 Ringkasan {jenis_akun}{(' ('+period_val+')') if period_val else ''}: {format_idr(total)}"

# ==================== MAIN PIPELINE ====================
pending_transaction: dict = {}

def retrain_intent_embeddings_if_needed():
    import time
    last_sync_file = "last_sync.txt"
    now = time.time()
    last = 0
    if os.path.exists(last_sync_file):
        last = float(open(last_sync_file).read().strip() or 0)
    if now - last > 3600:  # 1 jam
        os.system("python train_intent_embeddings.py")
        with open(last_sync_file, "w") as f:
            f.write(str(now) + "\n")

def process_user_input(user_input: str) -> str:
    global pending_transaction
    text = user_input.lower().strip()

    if text in ["ya", "y", "iya", "ok"] and pending_transaction:
        data = pending_transaction
        desc = data["Deskripsi"]
        tanggal = data.get("Tanggal") or datetime.now().strftime("%Y-%m-%d")
        semantic = semantic_lookup(desc)
        jenis_akun = semantic.get("jenis_akun") or detect_jenis_akun(desc)
        sub_kategori = semantic.get("sub_kategori") or detect_sub_kategori(desc)

        feedback = save_transaction_to_postgre({
            "Tanggal": tanggal,
            "Periode": tanggal[:7],
            "Deskripsi": desc,
            "Debit": 0 if jenis_akun == "Pendapatan" else data["amount"],
            "Kredit": data["amount"] if jenis_akun == "Pendapatan" else 0,
            "Jenis_Akun": jenis_akun,
            "Sub_Kategori": sub_kategori})
        pending_transaction = {}

        if feedback:
            return f"✅ Transaksi berhasil disimpan!\n\n{feedback}"
        else:
            return "✅ Transaksi berhasil disimpan!"

    intent = detect_intent(user_input)
    print(f"[DEBUG] Detected intent: {intent}")

    if intent == "catat":
        ok, msg, data = validate_and_parse_catat(user_input)
        if not ok:
            return f"⚠ {msg}"

        pending_transaction = data
        semantic = semantic_lookup(data["Deskripsi"])
        jenis_akun = semantic.get("jenis_akun") or detect_jenis_akun(data["Deskripsi"])
        sub_kategori = semantic.get("sub_kategori") or detect_sub_kategori(data["Deskripsi"])

        return f"""
        ⚠ Apakah maksud Anda ingin mencatat transaksi berikut?
        - Tanggal: {data['Tanggal']}
        - Deskripsi: {data['Deskripsi']}
        - Nominal: Rp {data['amount']:,}
        - Jenis Akun: {jenis_akun}
        - Sub Kategori: {sub_kategori}
        Ketik 'ya' untuk konfirmasi."""

    if intent in ["show_detail", "query_total", "query"]:
        return handle_query(user_input, intent=intent)

    if intent == "unknown":
        if "total" in text or "pengeluaran" in text or "pendapatan" in text:
            intent = "query_total"
        elif "rincian" in text or "daftar" in text or "tampilkan" in text or "lihat" in text:
            intent = "show_detail"

    log_feedback(user_input, intent, intent)
    retrain_intent_embeddings_if_needed()
    return "❓ Saya belum mengerti maksud Anda. Bisa ulangi maksud Anda?"