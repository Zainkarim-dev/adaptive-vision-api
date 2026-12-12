import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import TypedDict

import numpy as np


class LearnedCategory(TypedDict):
    label: str
    similarity: float
    examples: int


class FeedbackCategory(TypedDict):
    label: str
    feedback_count: int


class FeedbackSummary(TypedDict):
    total_examples: int
    total_categories: int
    categories: list[FeedbackCategory]


class FeedbackStore:
    def __init__(self, database_path: str | Path | None = None) -> None:
        configured_path = database_path or os.getenv("FEEDBACK_DB_PATH", "data/feedback.sqlite3")
        self.database_path = Path(configured_path)

    def _connect(self) -> sqlite3.Connection:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        return sqlite3.connect(self.database_path, timeout=30)

    def initialize(self) -> None:
        with closing(self._connect()) as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS feedback_examples (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    image BLOB NOT NULL,
                    labels_json TEXT NOT NULL,
                    embedding BLOB,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS feedback_categories (
                    label_key TEXT PRIMARY KEY,
                    label TEXT NOT NULL,
                    feedback_count INTEGER NOT NULL DEFAULT 0,
                    last_seen TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS feedback_prototypes (
                    label_key TEXT PRIMARY KEY,
                    label TEXT NOT NULL,
                    embedding_mean BLOB NOT NULL,
                    feedback_count INTEGER NOT NULL,
                    last_seen TEXT NOT NULL
                );
                """
            )
            columns = {
                row[1]
                for row in connection.execute("PRAGMA table_info(feedback_examples)")
            }
            if "embedding" not in columns:
                connection.execute("ALTER TABLE feedback_examples ADD COLUMN embedding BLOB")
            connection.commit()

    def record(
        self,
        image_bytes: bytes,
        labels: list[str],
        embedding: list[float],
    ) -> dict[str, int]:
        self.initialize()
        timestamp = datetime.now(timezone.utc).isoformat()
        normalized_labels: list[str] = []
        seen_labels: set[str] = set()
        for label in labels:
            normalized = " ".join(label.split())
            if not normalized:
                raise ValueError("Feedback labels must not be empty")
            label_key = normalized.casefold()
            if label_key not in seen_labels:
                seen_labels.add(label_key)
                normalized_labels.append(normalized)
        if not normalized_labels:
            raise ValueError("At least one feedback label is required")

        feature_vector = np.asarray(embedding, dtype=np.float32)
        vector_norm = np.linalg.norm(feature_vector)
        if feature_vector.ndim != 1 or not np.isfinite(vector_norm) or vector_norm == 0:
            raise ValueError("Image embedding must be a finite, non-zero vector")
        feature_vector = feature_vector / vector_norm

        with closing(self._connect()) as connection, connection:
            cursor = connection.execute(
                "INSERT INTO feedback_examples "
                "(image, labels_json, embedding, created_at) VALUES (?, ?, ?, ?)",
                (image_bytes, json.dumps(normalized_labels), feature_vector.tobytes(), timestamp),
            )
            if cursor.lastrowid is None:
                raise RuntimeError("SQLite did not return the feedback example ID")
            example_id = cursor.lastrowid

            for label in normalized_labels:
                label_key = label.casefold()
                connection.execute(
                    """
                    INSERT INTO feedback_categories (label_key, label, feedback_count, last_seen)
                    VALUES (?, ?, 1, ?)
                    ON CONFLICT(label_key) DO UPDATE SET
                        label = excluded.label,
                        feedback_count = feedback_categories.feedback_count + 1,
                        last_seen = excluded.last_seen
                    """,
                    (label_key, label, timestamp),
                )
                prototype = connection.execute(
                    "SELECT embedding_mean, feedback_count "
                    "FROM feedback_prototypes WHERE label_key = ?",
                    (label_key,),
                ).fetchone()
                if prototype is None:
                    mean_embedding = feature_vector
                    feedback_count = 1
                    connection.execute(
                        """
                        INSERT INTO feedback_prototypes
                            (label_key, label, embedding_mean, feedback_count, last_seen)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (label_key, label, mean_embedding.tobytes(), feedback_count, timestamp),
                    )
                else:
                    previous_mean = np.frombuffer(prototype[0], dtype=np.float32).copy()
                    if previous_mean.shape != feature_vector.shape:
                        raise ValueError("Feedback embeddings have incompatible dimensions")
                    feedback_count = int(prototype[1]) + 1
                    mean_embedding = (
                        previous_mean + (feature_vector - previous_mean) / feedback_count
                    )
                    connection.execute(
                        """
                        UPDATE feedback_prototypes
                        SET label = ?, embedding_mean = ?, feedback_count = ?, last_seen = ?
                        WHERE label_key = ?
                        """,
                        (label, mean_embedding.tobytes(), feedback_count, timestamp, label_key),
                    )

            example_count = connection.execute(
                "SELECT COUNT(*) FROM feedback_examples"
            ).fetchone()[0]
            category_count = connection.execute(
                "SELECT COUNT(*) FROM feedback_categories"
            ).fetchone()[0]

        return {
            "example_id": example_id,
            "total_examples": int(example_count),
            "total_categories": int(category_count),
        }

    def find_similar_categories(
        self,
        embedding: list[float],
        similarity_threshold: float = 0.85,
        limit: int = 10,
    ) -> list[LearnedCategory]:
        self.initialize()
        query_vector = np.asarray(embedding, dtype=np.float32)
        query_norm = np.linalg.norm(query_vector)
        if query_vector.ndim != 1 or not np.isfinite(query_norm) or query_norm == 0:
            raise ValueError("Image embedding must be a finite, non-zero vector")
        query_vector = query_vector / query_norm

        with closing(self._connect()) as connection:
            prototypes = connection.execute(
                "SELECT label, embedding_mean, feedback_count FROM feedback_prototypes"
            ).fetchall()

        matches: list[LearnedCategory] = []
        for label, embedding_bytes, feedback_count in prototypes:
            prototype = np.frombuffer(embedding_bytes, dtype=np.float32)
            if prototype.shape != query_vector.shape:
                continue
            prototype_norm = np.linalg.norm(prototype)
            if prototype_norm == 0:
                continue
            similarity = float(
                np.clip(np.dot(query_vector, prototype / prototype_norm), -1.0, 1.0)
            )
            if similarity >= similarity_threshold:
                matches.append(
                    {
                        "label": label,
                        "similarity": similarity,
                        "examples": int(feedback_count),
                    }
                )

        return sorted(matches, key=lambda item: item["similarity"], reverse=True)[:limit]

    def get_active_labels(self, limit: int = 50) -> list[str]:
        self.initialize()
        with closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT label
                FROM feedback_categories
                ORDER BY feedback_count DESC, last_seen DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [row[0] for row in rows]

    def get_summary(self) -> FeedbackSummary:
        self.initialize()
        with closing(self._connect()) as connection:
            example_count = connection.execute(
                "SELECT COUNT(*) FROM feedback_examples"
            ).fetchone()[0]
            categories = connection.execute(
                """
                SELECT label, feedback_count
                FROM feedback_categories
                ORDER BY feedback_count DESC, label COLLATE NOCASE
                """
            ).fetchall()

        return {
            "total_examples": int(example_count),
            "total_categories": len(categories),
            "categories": [
                {"label": str(label), "feedback_count": int(count)}
                for label, count in categories
            ],
        }


feedback_store = FeedbackStore()