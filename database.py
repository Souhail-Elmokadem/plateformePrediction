import sqlite3
from datetime import datetime

DB_NAME = "symphonie.db"


def get_connection():
    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS datasets (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        description TEXT,
        created_at TEXT
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS dataset_versions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        dataset_id INTEGER,
        version_name TEXT,
        stage TEXT,
        status TEXT,
        rows_count INTEGER DEFAULT 0,
        columns_count INTEGER DEFAULT 0,
        missing_values INTEGER DEFAULT 0,
        file_path TEXT,
        created_at TEXT,
        FOREIGN KEY(dataset_id) REFERENCES datasets(id)
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS files (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        dataset_version_id INTEGER,
        file_name TEXT,
        file_type TEXT,
        file_path TEXT,
        file_size INTEGER,
        uploaded_at TEXT,
        FOREIGN KEY(dataset_version_id) REFERENCES dataset_versions(id)
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS models (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        dataset_version_id INTEGER,
        algorithm TEXT,
        accuracy REAL,
        model_path TEXT,
        trained_at TEXT,
        FOREIGN KEY(dataset_version_id) REFERENCES dataset_versions(id)
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS audit_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        action TEXT,
        details TEXT,
        created_at TEXT
    )
    """)

    conn.commit()
    conn.close()


def add_log(action, details):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
    INSERT INTO audit_logs (action, details, created_at)
    VALUES (?, ?, ?)
    """, (
        action,
        details,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))

    conn.commit()
    conn.close()