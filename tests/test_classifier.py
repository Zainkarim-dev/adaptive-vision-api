import unittest
from unittest.mock import Mock, patch

from PIL import Image

from app.services.classifier import ImageRecognizer


class ImageRecognizerTests(unittest.TestCase):
    def test_predict_supplies_empty_text_to_blip_captioner(self) -> None:
        image = Image.new("RGB", (2, 2))
        recognizer = ImageRecognizer()
        captioner = Mock(return_value=[{"generated_text": "A test image."}])
        detector = Mock(return_value=[])
        recognizer.captioner = captioner
        recognizer.detector = detector

        with patch.object(recognizer, "_decode_image", return_value=image), patch.object(
            recognizer,
            "_load_models",
        ):
            result = recognizer.predict(b"image data")

        captioner.assert_called_once_with(image, max_new_tokens=50, text="")
        self.assertEqual(result["caption"], "A test image.")
        self.assertEqual(result["objects"], [])


if __name__ == "__main__":
    unittest.main()
