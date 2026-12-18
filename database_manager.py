import sqlite3
import os

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(PROJECT_ROOT, "data", "simulator.db")

def init_db():
    """Initializes the SQLite database file and creates the required tables if they don't exist."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # Create simulation runs table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS simulation_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            start_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            scenario TEXT,
            ai_enabled INTEGER,
            twin_enabled INTEGER
        )
    """)
    
    # Create metric logs table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS metric_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER,
            tick INTEGER,
            avg_latency REAL,
            avg_throughput REAL,
            avg_load REAL,
            health REAL,
            handovers INTEGER,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(run_id) REFERENCES simulation_runs(id)
        )
    """)
    
    # Create incident logs table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS incident_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER,
            tick INTEGER,
            node_id TEXT,
            attack_type TEXT,
            threat_level TEXT,
            confidence REAL,
            mitigated INTEGER,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(run_id) REFERENCES simulation_runs(id)
        )
    """)
    
    conn.commit()
    conn.close()

def start_run(scenario: str, ai_enabled: bool, twin_enabled: bool) -> int:
    """Inserts a new simulation run record and returns its unique run_id."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO simulation_runs (scenario, ai_enabled, twin_enabled) VALUES (?, ?, ?)",
        (scenario, int(ai_enabled), int(twin_enabled))
    )
    run_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return run_id

def log_metrics(run_id: int, tick: int, avg_latency: float, avg_throughput: float, avg_load: float, health: float, handovers: int):
    """Logs network-wide performance metrics for a specific simulation tick."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        """INSERT INTO metric_logs 
           (run_id, tick, avg_latency, avg_throughput, avg_load, health, handovers) 
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (run_id, tick, avg_latency, avg_throughput, avg_load, health, handovers)
    )
    conn.commit()
    conn.close()

def log_incident(run_id: int, tick: int, node_id: str, attack_type: str, threat_level: str, confidence: float, mitigated: bool):
    """Logs a security incident classified by the digital twin's IDS model."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        """INSERT INTO incident_logs 
           (run_id, tick, node_id, attack_type, threat_level, confidence, mitigated) 
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (run_id, tick, node_id, attack_type, threat_level, confidence, int(mitigated))
    )
    conn.commit()
    conn.close()

def get_recent_runs(limit: int = 50) -> list:
    """Fetches a list of the most recent simulation runs."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute(
        "SELECT id, start_time, scenario, ai_enabled, twin_enabled FROM simulation_runs ORDER BY id DESC LIMIT ?",
        (limit,)
    )
    rows = cursor.fetchall()
    conn.close()
    return [dict(row) for row in rows]

def get_metrics_for_run(run_id: int) -> list:
    """Fetches all sequential metric data logged for a specific run."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute(
        """SELECT tick, avg_latency, avg_throughput, avg_load, health, handovers, timestamp 
           FROM metric_logs WHERE run_id = ? ORDER BY tick ASC""",
        (run_id,)
    )
    rows = cursor.fetchall()
    conn.close()
    return [dict(row) for row in rows]

def get_incidents(limit: int = 100) -> list:
    """Fetches list of historical security threat incidents detected by the twin."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute(
        """SELECT id, run_id, tick, node_id, attack_type, threat_level, confidence, mitigated, timestamp 
           FROM incident_logs ORDER BY id DESC LIMIT ?""",
        (limit,)
    )
    rows = cursor.fetchall()
    conn.close()
    return [dict(row) for row in rows]
