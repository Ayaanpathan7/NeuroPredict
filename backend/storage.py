"""Saves every prediction to a small CSV file so the history page can show it."""
import csv
import threading
import uuid
from datetime import datetime
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"
HISTORY_FILE = DATA_DIR / "patient_history.csv"
COLUMNS = ["patient_id", "timestamp", "age", "gender", "updrs_score", "severity"]

_lock = threading.Lock()


def init_history():
    DATA_DIR.mkdir(exist_ok=True)
    if not HISTORY_FILE.exists():
        with open(HISTORY_FILE, "w", newline="") as f:
            csv.writer(f).writerow(COLUMNS)


def read_history():
    init_history()
    with _lock, open(HISTORY_FILE, newline="") as f:
        return list(csv.DictReader(f))


def save_prediction(age, gender, score, severity):
    init_history()
    patient_id = uuid.uuid4().hex[:8]
    row = [
        patient_id,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        age,
        gender,
        score,
        severity,
    ]
    with _lock, open(HISTORY_FILE, "a", newline="") as f:
        csv.writer(f).writerow(row)
    return patient_id


def delete_prediction(patient_id):
    rows = read_history()
    remaining = [r for r in rows if r["patient_id"] != patient_id]
    if len(remaining) == len(rows):
        return False
    with _lock, open(HISTORY_FILE, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(remaining)
    return True
