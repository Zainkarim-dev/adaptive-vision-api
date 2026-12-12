import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from app.services.feedback_store import FeedbackStore


class FeedbackStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temp_dir.name) / "feedback.sqlite3"
        self.store = FeedbackStore(self.database_path)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_record_updates_category_counts_and_visual_prototypes(self) -> None:
        first = self.store.record(b"image one", ["red panda"], [1.0, 0.0, 0.0])
        second = self.store.record(
            b"image two",
            ["red panda", "tea cup"],
            [0.8, 0.6, 0.0],
        )

        self.assertEqual(first["total_examples"], 1)
        self.assertEqual(second["total_examples"], 2)
        self.assertEqual(second["total_categories"], 2)
        summary = self.store.get_summary()
        self.assertEqual(summary["categories"][0]["label"], "red panda")
        self.assertEqual(summary["categories"][0]["feedback_count"], 2)

        matches = self.store.find_similar_categories([1.0, 0.0, 0.0], similarity_threshold=0.8)
        self.assertEqual(matches[0]["label"], "red panda")
        self.assertEqual(matches[0]["examples"], 2)
        self.assertGreater(matches[0]["similarity"], 0.9)

    def test_labels_are_deduplicated_case_insensitively(self) -> None:
        self.store.record(
            b"image",
            ["red panda", "Red Panda"],
            [1.0, 0.0],
        )

        summary = self.store.get_summary()
        self.assertEqual(summary["total_categories"], 1)
        self.assertEqual(summary["categories"][0]["feedback_count"], 1)

    def test_invalid_embedding_is_rejected_without_saving_example(self) -> None:
        with self.assertRaises(ValueError):
            self.store.record(b"image", ["cat"], [0.0, 0.0])

        self.assertEqual(self.store.get_summary()["total_examples"], 0)

    def test_initializes_existing_database_schema(self) -> None:
        with closing(sqlite3.connect(self.database_path)) as connection:
            connection.execute(
                "CREATE TABLE feedback_examples "
                "(id INTEGER PRIMARY KEY, image BLOB NOT NULL, "
                "labels_json TEXT NOT NULL, created_at TEXT NOT NULL)"
            )
            connection.execute(
                "CREATE TABLE feedback_categories "
                "(label_key TEXT PRIMARY KEY, label TEXT NOT NULL, "
                "feedback_count INTEGER NOT NULL, last_seen TEXT NOT NULL)"
            )
            connection.commit()

        self.store.initialize()
        with closing(sqlite3.connect(self.database_path)) as connection:
            columns = {
                row[1]
                for row in connection.execute("PRAGMA table_info(feedback_examples)")
            }
            tables = {
                row[0]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                )
            }

        self.assertIn("embedding", columns)
        self.assertIn("feedback_prototypes", tables)


if __name__ == "__main__":
    unittest.main()
