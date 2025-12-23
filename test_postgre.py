import psycopg2

conn = psycopg2.connect(
    dbname="bot_db",
    user="postgres",
    password="postgres123",
    host="localhost",
    port="6432"
)

cur = conn.cursor()
cur.execute("SELECT current_database();")
print(cur.fetchone())
print("berhasil tersambung")

cur.close()
conn.close()