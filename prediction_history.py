from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


HISTORY_DATABASE = Path(__file__).resolve().parent / "runs" / "prediction_history.sqlite3"


@contextmanager
def _connect(database_path: Path) -> Iterator[sqlite3.Connection]:
    database_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(database_path, timeout=10)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                source_filename TEXT NOT NULL,
                checkpoint TEXT NOT NULL,
                confidence REAL NOT NULL,
                detections_json TEXT NOT NULL,
                annotated_image BLOB NOT NULL
            )
            """
        )
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def save_prediction(
    *,
    source_filename: str,
    checkpoint: str,
    confidence: float,
    detections: list[dict[str, Any]],
    annotated_image: bytes,
    database_path: Path = HISTORY_DATABASE,
) -> str:
    prediction_id = uuid.uuid4().hex
    created_at = datetime.now(timezone.utc).isoformat(timespec="microseconds")
    detections_json = json.dumps(detections, ensure_ascii=True, allow_nan=False)

    with _connect(database_path) as connection:
        connection.execute(
            """
            INSERT INTO predictions (
                id, created_at, source_filename, checkpoint, confidence,
                detections_json, annotated_image
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                prediction_id,
                created_at,
                source_filename,
                checkpoint,
                confidence,
                detections_json,
                sqlite3.Binary(annotated_image),
            ),
        )
    return prediction_id


def prediction_count(database_path: Path = HISTORY_DATABASE) -> int:
    with _connect(database_path) as connection:
        row = connection.execute("SELECT COUNT(*) FROM predictions").fetchone()
    return int(row[0])


def list_predictions(
    *,
    limit: int = 25,
    offset: int = 0,
    database_path: Path = HISTORY_DATABASE,
) -> list[dict[str, Any]]:
    if limit < 1 or offset < 0:
        raise ValueError("limit must be positive and offset must not be negative.")
    with _connect(database_path) as connection:
        rows = connection.execute(
            """
            SELECT id, created_at, source_filename, checkpoint, confidence,
                   detections_json
            FROM predictions
            ORDER BY created_at DESC, id DESC
            LIMIT ? OFFSET ?
            """,
            (limit, offset),
        ).fetchall()
    return [
        {
            **dict(row),
            "detections": json.loads(row["detections_json"]),
        }
        for row in rows
    ]


def get_prediction(
    prediction_id: str,
    *,
    database_path: Path = HISTORY_DATABASE,
) -> dict[str, Any] | None:
    with _connect(database_path) as connection:
        row = connection.execute(
            """
            SELECT id, created_at, source_filename, checkpoint, confidence,
                   detections_json, annotated_image
            FROM predictions
            WHERE id = ?
            """,
            (prediction_id,),
        ).fetchone()
    if row is None:
        return None
    return {
        **dict(row),
        "detections": json.loads(row["detections_json"]),
    }


def delete_prediction(
    prediction_id: str,
    *,
    database_path: Path = HISTORY_DATABASE,
) -> None:
    with _connect(database_path) as connection:
        connection.execute("DELETE FROM predictions WHERE id = ?", (prediction_id,))
