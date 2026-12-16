import sqlite3
import pytest
import database


@pytest.fixture
def test_db(tmp_path, monkeypatch):

    db_path = tmp_path / "test_fleet.db"

    conn = sqlite3.connect(db_path)

    conn.executescript("""
        CREATE TABLE trucks (
            truck_id TEXT PRIMARY KEY,
            model TEXT NOT NULL,
            manufacture_year INTEGER,
            status TEXT
        );

        CREATE TABLE service_records (
            service_id INTEGER PRIMARY KEY,
            truck_id TEXT,
            service_date TEXT,
            issue TEXT,
            status TEXT
        );

        CREATE TABLE fuel_records (
            record_id INTEGER PRIMARY KEY,
            truck_id TEXT,
            record_date TEXT,
            distance_km REAL,
            fuel_litres REAL
        );

        INSERT INTO trucks VALUES
        ('T-101', 'Quon', 2021, 'Active'),
        ('T-315', 'Quon', 2023, 'Awaiting inspection');

        INSERT INTO service_records VALUES
        (1, 'T-315', '2026-10-15',
         'DPF warning light', 'Resolved'),

        (2, 'T-315', '2026-12-05',
         'DPF regeneration interruptions',
         'Awaiting inspection');

        INSERT INTO fuel_records VALUES
        (1, 'T-101', '2026-12-10', 800, 200),
        (2, 'T-315', '2026-12-10', 600, 200);
    """)

    conn.commit()
    conn.close()

    monkeypatch.setattr(database, "DB_PATH", db_path)

    return db_path