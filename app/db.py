import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

VERDICTS = ("ok", "review", "defect")

SCHEMA = """
CREATE TABLE IF NOT EXISTS checks (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    source_name TEXT,
    image_path TEXT,
    verdict TEXT NOT NULL,
    n_labels INTEGER NOT NULL,
    reasons_json TEXT NOT NULL,
    result_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    check_id TEXT NOT NULL REFERENCES checks(id),
    label_index INTEGER NOT NULL,
    operator_decision TEXT NOT NULL,
    correct_verdict TEXT,
    comment TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_checks_created ON checks(created_at);
CREATE INDEX IF NOT EXISTS idx_feedback_check ON feedback(check_id);
"""


def _now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


class HistoryDB:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._tx() as con:
            con.executescript(SCHEMA)

    @contextmanager
    def _tx(self):
        con = sqlite3.connect(self.path)
        con.row_factory = sqlite3.Row
        try:
            yield con
            con.commit()
        finally:
            con.close()

    def add_check(self, check_id, source_name, image_path, result):
        labels = result.get("labels", [])
        reasons = sorted({
            r for item in labels
            if item.get("verdict", {}).get("verdict") != "skipped"
            for r in item.get("verdict", {}).get("reasons", [])
        })
        with self._tx() as con:
            con.execute(
                "INSERT INTO checks VALUES (?,?,?,?,?,?,?,?)",
                (check_id, _now(), source_name,
                 str(image_path) if image_path else None,
                 result["verdict"], len(labels),
                 json.dumps(reasons, ensure_ascii=False),
                 json.dumps(result, ensure_ascii=False, default=str)),
            )

    def list_checks(self, verdict=None, limit=200):
        sql = ("SELECT id, created_at, source_name, image_path, verdict, "
               "n_labels, reasons_json FROM checks")
        args = []
        if verdict:
            sql += " WHERE verdict = ?"
            args.append(verdict)
        sql += " ORDER BY created_at DESC, rowid DESC LIMIT ?"
        args.append(limit)
        with self._tx() as con:
            return [dict(r) for r in con.execute(sql, args)]

    def get_check(self, check_id):
        with self._tx() as con:
            row = con.execute(
                "SELECT * FROM checks WHERE id = ?", (check_id,)
            ).fetchone()
        if row is None:
            return None
        data = dict(row)
        data["result"] = json.loads(data.pop("result_json"))
        data["reasons"] = json.loads(data.pop("reasons_json"))
        return data

    def clear_image_path(self, check_id):
        with self._tx() as con:
            con.execute("UPDATE checks SET image_path = NULL WHERE id = ?", (check_id,))

    def add_feedback(self, check_id, label_index, decision,
                     correct_verdict=None, comment=""):
        if decision not in ("confirmed", "wrong"):
            raise ValueError("decision must be 'confirmed' or 'wrong'")
        if decision == "wrong" and correct_verdict not in VERDICTS:
            raise ValueError("correct_verdict is required when decision is 'wrong'")
        with self._tx() as con:
            con.execute(
                "INSERT INTO feedback (check_id, label_index, operator_decision, "
                "correct_verdict, comment, created_at) VALUES (?,?,?,?,?,?)",
                (check_id, label_index, decision,
                 correct_verdict if decision == "wrong" else None,
                 comment or "", _now()),
            )

    def get_feedback(self, check_id):
        with self._tx() as con:
            return [dict(r) for r in con.execute(
                "SELECT * FROM feedback WHERE check_id = ? ORDER BY id", (check_id,))]
