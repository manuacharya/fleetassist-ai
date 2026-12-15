import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "data" / "fleet.db"

conn = sqlite3.connect(DB_PATH)
cursor = conn.cursor()

cursor.execute("PRAGMA foreign_keys = ON")

cursor.execute("""
CREATE TABLE IF NOT EXISTS trucks (
    truck_id TEXT PRIMARY KEY,
    model TEXT NOT NULL,
    manufacture_year INTEGER,
    status TEXT
)
""")

cursor.execute("""
CREATE TABLE IF NOT EXISTS service_records (
    service_id INTEGER PRIMARY KEY AUTOINCREMENT,
    truck_id TEXT NOT NULL,
    service_date TEXT NOT NULL,
    issue TEXT,
    status TEXT,
    FOREIGN KEY (truck_id) REFERENCES trucks(truck_id)
)
""")

cursor.execute("""
CREATE TABLE IF NOT EXISTS fuel_records (
    record_id INTEGER PRIMARY KEY AUTOINCREMENT,
    truck_id TEXT NOT NULL,
    record_date TEXT NOT NULL,
    distance_km REAL CHECK (distance_km >= 0),
    fuel_litres REAL CHECK (fuel_litres > 0),
    FOREIGN KEY (truck_id) REFERENCES trucks(truck_id)
)
""")

conn.commit()
conn.close()

print("Database and tables created successfully.")