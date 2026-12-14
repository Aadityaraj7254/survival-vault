
import sqlite3
from pathlib import Path

DB_PATH = Path("data/index/vault.sqlite")

conn = sqlite3.connect(DB_PATH)

print("=" * 60)
print("SURVIVAL VAULT - DATABASE SCHEMA INSPECTION")
print("=" * 60)

print("\n1. CHUNKS TABLE DEFINITION")

result = conn.execute("""
    SELECT sql
    FROM sqlite_master
    WHERE type = 'table'
      AND name = 'chunks'
""").fetchone()

print(result[0] if result else "chunks table does not exist")

print("\n2. CHUNKS TABLE INDEXES")

indexes = conn.execute("PRAGMA index_list('chunks')").fetchall()

for index in indexes:
    print(index)

print("\n3. CHUNKS TABLE COLUMNS")

columns = conn.execute("PRAGMA table_info('chunks')").fetchall()

for column in columns:
    print(column)

print("\n4. CURRENT ROW COUNT")

try:
    count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    print(count)
except sqlite3.OperationalError as error:
    print(error)

print("\n5. INDEX METADATA")

try:
    rows = conn.execute("SELECT * FROM index_meta").fetchall()
    for row in rows:
        print(row)
except sqlite3.OperationalError as error:
    print(error)

conn.close()

print("\nInspection complete.")
