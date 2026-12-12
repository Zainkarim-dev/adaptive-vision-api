import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

import app.main as api
from app.services.feedback_store import FeedbackStore


class ApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.store = FeedbackStore(Path(self.temp_dir.name) / "feedback.sqlite3")
        self.store.initialize()
        self.image_bytes = self.make_png()
        self.feedback_key_patch = patch.object(api, "FEEDBACK_API_KEY", "test-feedback-key")
        self.feedback_key_patch.start()
        self.store_patch = patch.object(api, "feedback_store", self.store)
        self.store_patch.start()
        self.client = TestClient(api.app)
        self.client_context = self.client.__enter__()
        self.addCleanup(self.close_client)

    def close_client(self) -> None:
        self.client.__exit__(None, None, None)
        self.store_patch.stop()
        self.feedback_key_patch.stop()
        self.temp_dir.cleanup()

    @staticmethod
    def make_png() -> bytes:
        image = Image.new("RGB", (24, 24), color="white")
        image_bytes = BytesIO()
        image.save(image_bytes, format="PNG")
        return image_bytes.getvalue()

    def upload(self, image_bytes: bytes | None = None) -> tuple[str, bytes, str]:
        return ("sample.png", image_bytes or self.image_bytes, "image/png")

    def test_home_and_static_assets_are_served(self) -> None:
        page = self.client_context.get("/")
        stylesheet = self.client_context.get("/static/styles.css")
        script = self.client_context.get("/static/app.js")

        self.assertEqual(page.status_code, 200)
        self.assertIn("Look closer.", page.text)
        self.assertEqual(stylesheet.status_code, 200)
        self.assertIn("--paper:", stylesheet.text)
        self.assertEqual(script.status_code, 200)
        self.assertIn("analyzeImage", script.text)

    def test_feedback_authentication_is_required(self) -> None:
        response = self.client_context.post(
            "/feedback",
            files={"file": self.upload()},
            data={"labels": ["ceramic cup"]},
        )

        self.assertEqual(response.status_code, 401)
        self.assertEqual(self.store.get_summary()["total_examples"], 0)

    def test_feedback_updates_prototype_used_by_classification(self) -> None:
        with patch.object(api.classifier, "embed", return_value=[1.0, 0.0, 0.0]), patch.object(
            api.classifier,
            "predict",
            return_value={"caption": "A ceramic cup.", "objects": []},
        ) as predict:
            feedback_response = self.client_context.post(
                "/feedback",
                headers={"X-Feedback-API-Key": "test-feedback-key"},
                files={"file": self.upload()},
                data={"labels": ["ceramic cup", "tea kettle"]},
            )
            classify_response = self.client_context.post(
                "/classify",
                files={"file": self.upload()},
            )

        self.assertEqual(feedback_response.status_code, 200, feedback_response.text)
        self.assertEqual(feedback_response.json()["total_categories"], 2)
        self.assertEqual(classify_response.status_code, 200, classify_response.text)
        response_body = classify_response.json()
        self.assertEqual(response_body["caption"], "A ceramic cup.")
        self.assertEqual(response_body["learned_categories"][0]["label"], "ceramic cup")
        self.assertIn("ceramic cup", predict.call_args.args[1])

    def test_normal_classification_upload_is_not_saved(self) -> None:
        with patch.object(
            api.classifier,
            "predict",
            return_value={"caption": "A scene.", "objects": []},
        ):
            response = self.client_context.post(
                "/classify",
                files={"file": self.upload()},
            )

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.store.get_summary()["total_examples"], 0)

    def test_invalid_uploads_are_rejected(self) -> None:
        unsupported = self.client_context.post(
            "/classify",
            files={"file": ("notes.txt", b"text", "text/plain")},
        )
        invalid_image = self.client_context.post(
            "/feedback",
            headers={"X-Feedback-API-Key": "test-feedback-key"},
            files={"file": self.upload(b"not an image")},
            data={"labels": ["cat"]},
        )

        self.assertEqual(unsupported.status_code, 400)
        self.assertEqual(invalid_image.status_code, 400)
        self.assertEqual(self.store.get_summary()["total_examples"], 0)

    def test_feedback_category_endpoint_requires_key_and_lists_categories(self) -> None:
        self.store.record(self.image_bytes, ["mug"], [1.0, 0.0])
        denied = self.client_context.get("/feedback/categories")
        allowed = self.client_context.get(
            "/feedback/categories",
            headers={"X-Feedback-API-Key": "test-feedback-key"},
        )

        self.assertEqual(denied.status_code, 401)
        self.assertEqual(allowed.status_code, 200)
        self.assertEqual(allowed.json()["categories"][0]["label"], "mug")


if __name__ == "__main__":
    unittest.main()
