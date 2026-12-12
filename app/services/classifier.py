import io
import logging
import threading
from typing import Any

import torch
import torch.nn.functional as functional
from PIL import Image
from torchvision import models
from transformers import pipeline

logger = logging.getLogger(__name__)

CAPTION_MODEL = "Salesforce/blip-image-captioning-base"
DETECTION_MODEL = "IDEA-Research/grounding-dino-tiny"
DETECTION_THRESHOLD = 0.3

DEFAULT_LABELS = [
    "person", "face", "clothing", "hat", "shoes", "bag", "backpack", "umbrella",
    "glasses", "watch", "jewelry", "dog", "cat", "bird", "horse", "cow", "sheep",
    "goat", "pig", "chicken", "duck", "rabbit", "mouse", "squirrel", "bear", "deer",
    "fox", "elephant", "giraffe", "zebra", "monkey", "snake", "lizard", "turtle",
    "frog", "fish", "shark", "whale", "dolphin", "insect", "butterfly", "spider",
    "car", "truck", "bus", "motorcycle", "bicycle", "scooter", "train", "airplane",
    "helicopter", "boat", "ship", "traffic light", "street sign", "road", "building",
    "house", "bridge", "tree", "plant", "flower", "grass", "mountain", "waterfall",
    "river", "lake", "ocean", "cloud", "food", "fruit", "vegetable", "bread", "cake",
    "pizza", "sandwich", "bowl", "cup", "bottle", "can", "plate", "chair", "table",
    "sofa", "bed", "desk", "lamp", "door", "window", "book", "phone", "laptop",
    "computer", "keyboard", "mouse", "television", "camera", "headphones", "tool",
    "sports equipment", "ball", "musical instrument", "sign", "document", "screen",
]


class ImageRecognizer:
    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.pipeline_device = 0 if self.device.type == "cuda" else -1
        self.captioner: Any | None = None
        self.detector: Any | None = None
        self.feature_extractor: torch.nn.Module | None = None
        self.feature_transform: Any | None = None
        self._load_lock = threading.Lock()

    @property
    def model_loaded(self) -> bool:
        return self.captioner is not None and self.detector is not None

    def _load_models(self) -> None:
        if self.model_loaded:
            return

        with self._load_lock:
            if self.model_loaded:
                return

            logger.info("Loading image captioning and open-vocabulary detection models")
            captioner = pipeline(
                "image-text-to-text",
                model=CAPTION_MODEL,
                device=self.pipeline_device,
            )
            detector = pipeline(
                "zero-shot-object-detection",
                model=DETECTION_MODEL,
                device=self.pipeline_device,
            )
            self.captioner = captioner
            self.detector = detector
            logger.info("Image recognition models loaded")

    @staticmethod
    def _decode_image(image_bytes: bytes) -> Image.Image:
        try:
            with Image.open(io.BytesIO(image_bytes)) as source_image:
                return source_image.convert("RGB")
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            raise ValueError("Invalid image data") from exc

    def validate_image(self, image_bytes: bytes) -> None:
        self._decode_image(image_bytes)

    def _load_feature_extractor(self) -> None:
        if self.feature_extractor is not None:
            return

        with self._load_lock:
            if self.feature_extractor is not None:
                return

            weights = models.EfficientNet_B0_Weights.DEFAULT
            feature_extractor = models.efficientnet_b0(weights=weights)
            feature_extractor.classifier[1] = torch.nn.Identity()
            feature_extractor.eval().to(self.device)
            self.feature_extractor = feature_extractor
            self.feature_transform = weights.transforms()

    @torch.inference_mode()
    def embed(self, image_bytes: bytes) -> list[float]:
        image = self._decode_image(image_bytes)
        self._load_feature_extractor()
        feature_extractor = self.feature_extractor
        feature_transform = self.feature_transform
        if feature_extractor is None or feature_transform is None:
            raise RuntimeError("Image feature extractor failed to initialize")
        image_tensor = feature_transform(image).unsqueeze(0).to(self.device)
        features = feature_extractor(image_tensor)
        embedding = functional.normalize(features, p=2, dim=1)[0]
        return embedding.cpu().tolist()

    @torch.inference_mode()
    def predict(
        self,
        image_bytes: bytes,
        candidate_labels: list[str] | None = None,
    ) -> dict[str, Any]:
        image = self._decode_image(image_bytes)
        self._load_models()
        captioner = self.captioner
        detector = self.detector
        if captioner is None or detector is None:
            raise RuntimeError("Image recognition models failed to initialize")
        caption_results = captioner(image, max_new_tokens=50, text="")
        labels = list(dict.fromkeys([*DEFAULT_LABELS, *(candidate_labels or [])]))
        detections = detector(
            image,
            candidate_labels=labels,
            threshold=DETECTION_THRESHOLD,
        )
        generated_text = caption_results[0]["generated_text"]
        if isinstance(generated_text, list):
            caption = next(
                (
                    message["content"]
                    for message in reversed(generated_text)
                    if message.get("role") == "assistant"
                ),
                "",
            )
        else:
            caption = str(generated_text)

        return {
            "caption": caption.strip(),
            "objects": [
                {
                    "label": detection["label"],
                    "confidence": float(detection["score"]),
                    "box": {
                        key: round(float(value), 2)
                        for key, value in detection["box"].items()
                    },
                }
                for detection in detections
            ],
        }


classifier = ImageRecognizer()

