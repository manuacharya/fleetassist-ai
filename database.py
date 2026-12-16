import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "data" / "fleet.db"


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def get_latest_service(truck_id: str):
    conn = get_connection()

    try:
        query = """
        SELECT
            truck_id,
            service_date,
            issue,
            status
        FROM service_records
        WHERE truck_id = ?
        ORDER BY service_date DESC, service_id DESC
        LIMIT 1
        """

        row = conn.execute(
            query, (truck_id.strip().upper(),)
        ).fetchone()

        return dict(row) if row else None

    finally:
        conn.close()


def get_service_history(truck_id: str):
    conn = get_connection()

    try:
        query = """
        SELECT truck_id, service_date, issue, status
        FROM service_records
        WHERE truck_id = ?
        ORDER BY service_date DESC, service_id DESC
        """

        rows = conn.execute(
            query, (truck_id.strip().upper(),)
        ).fetchall()

        return [dict(row) for row in rows]

    finally:
        conn.close()

def get_trucks_by_status(status: str):
    conn = get_connection()

    try:
        query = """
        SELECT truck_id, model, manufacture_year, status
        FROM trucks
        WHERE LOWER(status) = LOWER(?)
        ORDER BY truck_id
        """

        rows = conn.execute(
            query, (status.strip(),)
        ).fetchall()

        return [dict(row) for row in rows]

    finally:
        conn.close()

def get_fleet_fuel_efficiency():
    conn = get_connection()

    try:
        query = """
        SELECT
            t.truck_id,
            t.model,
            SUM(f.distance_km) AS total_distance,
            SUM(f.fuel_litres) AS total_fuel,
            ROUND(
                SUM(f.distance_km) / SUM(f.fuel_litres), 2
            ) AS efficiency_kmpl
        FROM trucks t
        INNER JOIN fuel_records f
            ON t.truck_id = f.truck_id
        GROUP BY t.truck_id, t.model
        ORDER BY efficiency_kmpl DESC
        """

        rows = conn.execute(query).fetchall()

        return [dict(row) for row in rows]

    finally:
        conn.close()

def get_fleet_summary():

    conn = get_connection()

    try:

        truck_query = """
        SELECT
            COUNT(*) AS total_trucks,
            COUNT(CASE WHEN status = 'Active'
                THEN 1 END) AS active_trucks,
            COUNT(CASE WHEN status = 'Under maintenance'
                THEN 1 END) AS under_maintenance,
            COUNT(CASE WHEN status = 'Awaiting inspection'
                THEN 1 END) AS awaiting_inspection,
            ROUND(
                100.0 * COUNT(CASE WHEN status = 'Active'
                    THEN 1 END) / NULLIF(COUNT(*), 0),
                2
            ) AS availability_pct
        FROM trucks
        """

        fuel_query = """
        SELECT
            SUM(distance_km) AS total_distance_km,
            SUM(fuel_litres) AS total_fuel_litres,
            ROUND(
                SUM(distance_km) /
                NULLIF(SUM(fuel_litres), 0),
                2
            ) AS fleet_efficiency_kmpl
        FROM fuel_records
        """

        truck_summary = dict(
            conn.execute(truck_query).fetchone()
        )

        fuel_summary = dict(
            conn.execute(fuel_query).fetchone()
        )

        return {
            **truck_summary,
            **fuel_summary
        }

    finally:

        conn.close()


if __name__ == "__main__":

    print("\n--- Latest Service ---")
    print(get_latest_service("T-315"))

    print("\n--- Service History ---")
    for row in get_service_history("T-315"):
        print(row)

    print("\n--- Trucks Awaiting Inspection ---")
    for row in get_trucks_by_status("Awaiting inspection"):
        print(row)

    print("\n--- Fleet Fuel Efficiency ---")
    for row in get_fleet_fuel_efficiency():
        print(row)