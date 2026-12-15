import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "data" / "fleet.db"

conn = sqlite3.connect(DB_PATH)
cursor = conn.cursor()

cursor.execute("PRAGMA foreign_keys = ON")

trucks = [
    ("T-101", "Quon", 2021, "Active"),
    ("T-202", "Quester", 2022, "Under maintenance"),
    ("T-315", "Quon", 2023, "Awaiting inspection"),
    ("T-410", "Croner", 2020, "Active"),
    ("T-505", "Quester", 2024, "Active")
]

cursor.executemany("""
INSERT OR IGNORE INTO trucks
(truck_id, model, manufacture_year, status)
VALUES (?, ?, ?, ?)
""", trucks)

service_records = [
    (1, "T-101", "2026-11-10", "Engine oil leak", "Resolved"),
    (2, "T-202", "2026-12-01", "Brake pressure warning", "Pending inspection"),
    (3, "T-315", "2026-12-05", "DPF regeneration interruptions", "Awaiting inspection"),
    (4, "T-410", "2026-11-20", "Battery replacement", "Resolved"),
    (5, "T-505", "2026-12-02", "Routine maintenance", "Resolved"),
    (6, "T-101", "2026-10-05", "Air filter replacement", "Resolved"),
    (7, "T-315", "2026-10-15", "DPF warning light", "Resolved")
]

cursor.executemany("""
INSERT OR IGNORE INTO service_records
(service_id, truck_id, service_date, issue, status)
VALUES (?, ?, ?, ?, ?)
""", service_records)

fuel_records = [
    (1, "T-101", "2026-12-10", 800, 200),
    (2, "T-202", "2026-12-10", 900, 250),
    (3, "T-315", "2026-12-10", 600, 200),
    (4, "T-410", "2026-12-10", 750, 150),
    (5, "T-505", "2026-12-10", 850, 200)
]

cursor.executemany("""
INSERT OR IGNORE INTO fuel_records
(record_id, truck_id, record_date, distance_km, fuel_litres)
VALUES (?, ?, ?, ?, ?)
""", fuel_records)

conn.commit()

for table in ["trucks", "service_records", "fuel_records"]:
    count = cursor.execute(
        f"SELECT COUNT(*) FROM {table}"
    ).fetchone()[0]

    print(f"{table}: {count} records")

conn.close()

print("Database populated successfully.")