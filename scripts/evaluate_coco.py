from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import shutil
import sys
import time
import urllib.request
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Any

import torch

from app.services.classifier import (
    CAPTION_MODEL,
    DEFAULT_LABELS,
    DETECTION_MODEL,
    DETECTION_THRESHOLD,
    classifier,
)

COCO_DATASET_REVISION = "cf0b22332314a937e9dc8a1957b21725430bb41d"
COCO_PARQUET_URL = (
    "https://huggingface.co/datasets/detection-datasets/coco/resolve/"
    f"{COCO_DATASET_REVISION}/data/val-00000-of-00002-c4f2e391ee4aba11.parquet"
)
COCO_PARQUET_SIZE = 403_698_375
DETECTION_INFERENCE_BATCH_SIZE = 8
COCO_CLASS_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
    "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
    "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book",
    "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
]
IOU_THRESHOLD = 0.5
LABEL_ALIASES = {
    "cell phone": "phone",
    "couch": "sofa",
    "dining table": "table",
    "handbag": "bag",
    "potted plant": "plant",
    "sports ball": "ball",
    "suitcase": "bag",
    "tv": "television",
}

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Detection:
    label: str
    box: Box
    confidence: float = 1.0


@dataclass(frozen=True)
class ImageScore:
    true_positives: int
    false_positives: int
    false_negatives: int
    excluded_predictions: int
    excluded_ground_truth: int
    expected_labels: frozenset[str]
    predicted_labels: frozenset[str]
    per_class: dict[str, tuple[int, int, int]]


@dataclass
class MetricCounts:
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    exact_label_matches: int = 0
    per_class: dict[str, list[int]] = field(default_factory=dict)

    def add(self, score: ImageScore) -> None:
        self.true_positives += score.true_positives
        self.false_positives += score.false_positives
        self.false_negatives += score.false_negatives
        self.exact_label_matches += score.expected_labels == score.predicted_labels
        for label, counts in score.per_class.items():
            totals = self.per_class.setdefault(label, [0, 0, 0])
            for index, count in enumerate(counts):
                totals[index] += count


def normalize_label(label: str) -> str:
    normalized = " ".join(label.casefold().split())
    return LABEL_ALIASES.get(normalized, normalized)


def intersection_over_union(first: Box, second: Box) -> float:
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union else 0.0


def score_image(
    predictions: list[Detection],
    ground_truth: list[Detection],
    supported_labels: set[str],
    iou_threshold: float = IOU_THRESHOLD,
) -> ImageScore:
    supported = {normalize_label(label) for label in supported_labels}
    eligible_predictions = [
        Detection(normalize_label(item.label), item.box, item.confidence)
        for item in predictions
        if normalize_label(item.label) in supported
    ]
    eligible_ground_truth = [
        Detection(normalize_label(item.label), item.box, item.confidence)
        for item in ground_truth
        if normalize_label(item.label) in supported
    ]

    unmatched_ground_truth = set(range(len(eligible_ground_truth)))
    per_class: dict[str, list[int]] = {}
    true_positives = 0
    false_positives = 0
    for prediction in sorted(
        eligible_predictions,
        key=lambda item: item.confidence,
        reverse=True,
    ):
        candidates = [
            (
                intersection_over_union(
                    prediction.box,
                    eligible_ground_truth[index].box,
                ),
                index,
            )
            for index in unmatched_ground_truth
            if eligible_ground_truth[index].label == prediction.label
        ]
        best_iou, best_index = max(candidates, default=(0.0, -1))
        counts = per_class.setdefault(prediction.label, [0, 0, 0])
        if best_index >= 0 and best_iou >= iou_threshold:
            unmatched_ground_truth.remove(best_index)
            true_positives += 1
            counts[0] += 1
        else:
            false_positives += 1
            counts[1] += 1

    false_negatives = len(unmatched_ground_truth)
    for index in unmatched_ground_truth:
        label = eligible_ground_truth[index].label
        per_class.setdefault(label, [0, 0, 0])[2] += 1

    return ImageScore(
        true_positives=true_positives,
        false_positives=false_positives,
        false_negatives=false_negatives,
        excluded_predictions=len(predictions) - len(eligible_predictions),
        excluded_ground_truth=len(ground_truth) - len(eligible_ground_truth),
        expected_labels=frozenset(item.label for item in eligible_ground_truth),
        predicted_labels=frozenset(item.label for item in eligible_predictions),
        per_class={
            label: (counts[0], counts[1], counts[2])
            for label, counts in per_class.items()
        },
    )


def safe_ratio(numerator: int | float, denominator: int | float) -> float:
    return numerator / denominator if denominator else 0.0


def detection_metrics(
    true_positives: int,
    false_positives: int,
    false_negatives: int,
) -> dict[str, float]:
    precision = safe_ratio(true_positives, true_positives + false_positives)
    recall = safe_ratio(true_positives, true_positives + false_negatives)
    f1 = safe_ratio(2 * precision * recall, precision + recall)
    object_jaccard_accuracy = safe_ratio(
        true_positives,
        true_positives + false_positives + false_negatives,
    )
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "object_jaccard_accuracy": object_jaccard_accuracy,
    }


def summarize_metrics(counts: MetricCounts, image_count: int) -> dict[str, Any]:
    total = (
        counts.true_positives
        + counts.false_positives
        + counts.false_negatives
    )
    return {
        "images": image_count,
        "true_positives": counts.true_positives,
        "false_positives": counts.false_positives,
        "false_negatives": counts.false_negatives,
        "image_exact_label_accuracy": safe_ratio(
            counts.exact_label_matches,
            image_count,
        ),
        **detection_metrics(
            counts.true_positives,
            counts.false_positives,
            counts.false_negatives,
        ),
        "scored_objects": total,
        "per_class": {
            label: {
                "true_positives": values[0],
                "false_positives": values[1],
                "false_negatives": values[2],
                **detection_metrics(*values),
            }
            for label, values in sorted(counts.per_class.items())
        },
    }


def download_file(
    url: str,
    destination: Path,
    expected_size: int | None = None,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = destination.with_name(destination.name + ".part")
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "ML-II-COCO-evaluation/1.0"},
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            content_length = response.headers.get("Content-Length")
            if expected_size is not None and content_length != str(expected_size):
                raise ValueError(
                    f"Unexpected download size for {url}: {content_length!r}"
                )
            with temporary_path.open("wb") as output:
                shutil.copyfileobj(response, output)
        if expected_size is not None and temporary_path.stat().st_size != expected_size:
            raise ValueError(f"Downloaded file has an unexpected size: {temporary_path}")
        temporary_path.replace(destination)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def ensure_parquet(dataset_dir: Path) -> Path:
    parquet_path = dataset_dir / "val-00000-of-00002-c4f2e391ee4aba11.parquet"
    if not parquet_path.exists():
        print(f"Downloading pinned COCO validation shard to {parquet_path}", file=sys.stderr)
        download_file(COCO_PARQUET_URL, parquet_path, COCO_PARQUET_SIZE)
    return parquet_path


def load_coco_samples(
    parquet_path: Path,
    images_dir: Path,
    image_count: int,
) -> tuple[list[dict[str, Any]], dict[int, list[Detection]], int]:
    try:
        import pyarrow.parquet as parquet
    except ImportError as exc:
        raise RuntimeError(
            "Install evaluation dependencies with "
            "`uv sync --locked --group dev --group evaluation`."
        ) from exc

    with parquet_path.open("rb") as source:
        parquet_file = parquet.ParquetFile(source)
        batches = parquet_file.iter_batches(
            batch_size=image_count,
            columns=["image_id", "image", "width", "height", "objects"],
        )
        batch = next(batches, None)
    if batch is None:
        return [], {}, 0

    annotations_by_image: dict[int, list[Detection]] = defaultdict(list)
    images: list[dict[str, Any]] = []
    annotation_count = 0
    for row in batch.to_pylist():
        image_id = int(row["image_id"])
        image_data = row["image"]
        image_bytes = image_data.get("bytes")
        if not image_bytes:
            raise ValueError(f"COCO image {image_id} has no embedded image data")
        file_name = f"{image_id:012d}.jpg"
        image_path = images_dir / file_name
        if not image_path.exists():
            image_path.parent.mkdir(parents=True, exist_ok=True)
            image_path.write_bytes(image_bytes)
        images.append(
            {
                "id": image_id,
                "file_name": file_name,
                "width": int(row["width"]),
                "height": int(row["height"]),
            }
        )

        objects = row["objects"]
        labels = objects["category"]
        boxes = objects["bbox"]
        if len(labels) != len(boxes):
            raise ValueError(f"COCO image {image_id} has mismatched labels and boxes")
        for label_index, (left, top, right, bottom) in zip(labels, boxes):
            if not isinstance(label_index, int) or not 0 <= label_index < len(
                COCO_CLASS_NAMES
            ):
                raise ValueError(f"Unknown COCO class index: {label_index}")
            image_width = int(row["width"])
            image_height = int(row["height"])
            if (
                left < -1
                or top < -1
                or right < left
                or bottom < top
                or right > image_width + 1
                or bottom > image_height + 1
            ):
                raise ValueError(
                    f"COCO annotation for image {image_id} has box "
                    f"{(left, top, right, bottom)} outside the "
                    f"{image_width}x{image_height} "
                    "image. The mirror's image and annotation coordinate scales do "
                    "not match; refusing to score this sample."
                )
            annotations_by_image[image_id].append(
                Detection(
                    label=COCO_CLASS_NAMES[label_index],
                    box=(left, top, right, bottom),
                )
            )
        annotation_count += len(boxes)
    return images, annotations_by_image, annotation_count


def detection_from_detector_output(item: dict[str, Any]) -> Detection:
    box_data = item["box"]
    return Detection(
        label=item["label"],
        box=(
            float(box_data["xmin"]),
            float(box_data["ymin"]),
            float(box_data["xmax"]),
            float(box_data["ymax"]),
        ),
        confidence=float(item["score"]),
    )


def percentile(values: list[float], percentage: float) -> float:
    ordered = sorted(values)
    index = max(0, math.ceil(percentage * len(ordered)) - 1)
    return ordered[index]


def aggregate_image_results(
    image_results: list[dict[str, Any]],
) -> tuple[MetricCounts, int, int, list[float]]:
    counts = MetricCounts()
    excluded_ground_truth = 0
    excluded_predictions = 0
    latencies: list[float] = []
    for result in image_results:
        counts.true_positives += result["true_positives"]
        counts.false_positives += result["false_positives"]
        counts.false_negatives += result["false_negatives"]
        counts.exact_label_matches += result["exact_label_match"]
        excluded_ground_truth += result["excluded_ground_truth"]
        excluded_predictions += result["excluded_predictions"]
        latencies.append(result["latency_seconds"])
        for label, values in result["per_class"].items():
            totals = counts.per_class.setdefault(label, [0, 0, 0])
            for index, value in enumerate(values):
                totals[index] += value
    return counts, excluded_ground_truth, excluded_predictions, latencies


def write_report(output_path: Path, report: dict[str, Any]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(output_path.name + ".tmp")
    temporary_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(output_path)


def run_evaluation(
    dataset_dir: Path,
    image_count: int,
    warmup_count: int,
    output_path: Path,
) -> dict[str, Any]:
    parquet_path = ensure_parquet(dataset_dir)
    images_dir = dataset_dir / "val2017"
    images, annotations_by_image, total_annotations = load_coco_samples(
        parquet_path,
        images_dir,
        image_count,
    )
    if not images:
        raise ValueError("The COCO annotations contain no images to evaluate")

    default_labels = {
        normalize_label(label)
        for label in DEFAULT_LABELS
    }
    candidate_labels = [
        name
        for name in COCO_CLASS_NAMES
        if normalize_label(name) in default_labels
    ]
    supported_labels = {normalize_label(label) for label in candidate_labels}
    image_bytes = [
        (images_dir / image["file_name"]).read_bytes()
        for image in images
    ]
    decoded_images = [
        classifier._decode_image(content)
        for content in image_bytes
    ]

    runtime = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": version("transformers"),
        "device": str(classifier.device),
        "processor": platform.processor() or platform.machine(),
        "torch_threads": torch.get_num_threads(),
        "warmup_calls": warmup_count,
    }
    run_config = {
        "image_ids": [image["id"] for image in images],
        "dataset_revision": COCO_DATASET_REVISION,
        "annotation_box_format": "xyxy",
        "detector": DETECTION_MODEL,
        "candidate_labels": candidate_labels,
        "confidence_threshold": DETECTION_THRESHOLD,
        "iou_threshold": IOU_THRESHOLD,
        "inference_batch_size": DETECTION_INFERENCE_BATCH_SIZE,
        "runtime": runtime,
    }
    config_hash = hashlib.sha256(
        json.dumps(run_config, sort_keys=True).encode("utf-8")
    ).hexdigest()

    image_results_by_id: dict[int, dict[str, Any]] = {}
    created_at = datetime.now(timezone.utc).isoformat()
    warmup_seconds = 0.0
    if output_path.exists():
        existing_report = json.loads(output_path.read_text(encoding="utf-8"))
        if existing_report.get("run_config_sha256") != config_hash:
            if (
                existing_report.get("status") == "in_progress"
                and not existing_report.get("image_results")
            ):
                created_at = datetime.now(timezone.utc).isoformat()
            else:
                raise ValueError(
                    f"Existing report at {output_path} has a different evaluation "
                    "configuration; choose a different --output path."
                )
        elif existing_report.get("status") == "complete":
            return existing_report
        elif existing_report.get("status") != "in_progress":
            raise ValueError(f"Existing report at {output_path} cannot be resumed")
        else:
            for result in existing_report.get("image_results", []):
                image_id = int(result["image_id"])
                if image_id not in {image["id"] for image in images}:
                    raise ValueError(f"Existing report contains unexpected image {image_id}")
                if image_id in image_results_by_id:
                    raise ValueError(f"Existing report repeats image {image_id}")
                image_results_by_id[image_id] = result
            created_at = existing_report["created_at"]
            warmup_seconds = existing_report["runtime"]["warmup_seconds"]

    def build_report(status: str) -> dict[str, Any]:
        image_results = [
            image_results_by_id[image["id"]]
            for image in images
            if image["id"] in image_results_by_id
        ]
        counts, excluded_ground_truth, excluded_predictions, latencies = (
            aggregate_image_results(image_results)
        )
        completed_image_ids = [result["image_id"] for result in image_results]
        annotations_evaluated = sum(
            len(annotations_by_image.get(image_id, []))
            for image_id in completed_image_ids
        )
        scored_ground_truth = annotations_evaluated - excluded_ground_truth
        report = {
            "status": status,
            "created_at": created_at,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "run_config_sha256": config_hash,
            "dataset": {
                "name": "COCO 2017 validation",
                "source": "detection-datasets/coco",
                "source_revision": COCO_DATASET_REVISION,
                "annotation_box_format": "xyxy",
                "parquet_shard": parquet_path.name,
                "image_selection": "first rows in the pinned validation shard",
                "image_ids": [image["id"] for image in images],
                "images_requested": image_count,
                "images_in_subset": len(images),
                "images_evaluated": len(image_results),
                "annotations_total": total_annotations,
                "annotations_evaluated": annotations_evaluated,
                "unsupported_ground_truth_excluded": excluded_ground_truth,
                "predictions_excluded": excluded_predictions,
                "ground_truth_in_scored_classes": scored_ground_truth,
                "ground_truth_class_coverage": safe_ratio(
                    scored_ground_truth,
                    annotations_evaluated,
                ),
                "crowd_flags_available": False,
            },
            "models": {
                "caption": CAPTION_MODEL,
                "detector": DETECTION_MODEL,
                "confidence_threshold": DETECTION_THRESHOLD,
                "iou_threshold": IOU_THRESHOLD,
                "candidate_labels": candidate_labels,
                "class_policy": (
                    "Only COCO categories with a normalized equivalent among the "
                    "service's default candidate labels are queried and scored. "
                    "The mirror does not expose crowd flags."
                ),
            },
            "runtime": {
                **runtime,
                "inference_batch_size": DETECTION_INFERENCE_BATCH_SIZE,
                "warmup_seconds": warmup_seconds,
            },
            "accuracy": summarize_metrics(counts, len(image_results)),
            "performance": {
                "scope": (
                    "object detector inference only; caption generation excluded"
                ),
                "mean_latency_seconds": (
                    sum(latencies) / len(latencies) if latencies else None
                ),
                "p50_latency_seconds": percentile(latencies, 0.50) if latencies else None,
                "p95_latency_seconds": percentile(latencies, 0.95) if latencies else None,
                "max_latency_seconds": max(latencies) if latencies else None,
                "images_per_second": (
                    len(latencies) / sum(latencies) if latencies else None
                ),
                "latency_samples": latencies,
            },
            "image_results": image_results,
        }
        return report

    if len(image_results_by_id) == len(images):
        complete_report = build_report("complete")
        write_report(output_path, complete_report)
        return complete_report

    classifier._load_models()
    detector = classifier.detector
    if detector is None:
        raise RuntimeError("The object detector failed to initialize")

    if not image_results_by_id and warmup_count:
        warmup_started = time.perf_counter()
        for index in range(warmup_count):
            detector(
                decoded_images[index % len(decoded_images)],
                candidate_labels=candidate_labels,
                threshold=DETECTION_THRESHOLD,
                batch_size=DETECTION_INFERENCE_BATCH_SIZE,
            )
        warmup_seconds = time.perf_counter() - warmup_started

    write_report(output_path, build_report("in_progress"))
    for image, decoded_image in zip(images, decoded_images):
        image_id = image["id"]
        if image_id in image_results_by_id:
            continue
        started = time.perf_counter()
        detections = detector(
            decoded_image,
            candidate_labels=candidate_labels,
            threshold=DETECTION_THRESHOLD,
            batch_size=DETECTION_INFERENCE_BATCH_SIZE,
        )
        latency = time.perf_counter() - started
        score = score_image(
            predictions=[
                detection_from_detector_output(item)
                for item in detections
            ],
            ground_truth=annotations_by_image.get(image_id, []),
            supported_labels=supported_labels,
        )
        raw_predictions = [
            {
                "label": item["label"],
                "confidence": float(item["score"]),
                "box": {
                    key: float(value)
                    for key, value in item["box"].items()
                },
            }
            for item in detections
        ]
        ground_truth = annotations_by_image.get(image_id, [])
        for prediction in raw_predictions:
            predicted_detection = Detection(
                label=prediction["label"],
                box=(
                    prediction["box"]["xmin"],
                    prediction["box"]["ymin"],
                    prediction["box"]["xmax"],
                    prediction["box"]["ymax"],
                ),
                confidence=prediction["confidence"],
            )
            matching_ious = [
                (
                    intersection_over_union(predicted_detection.box, target.box),
                    normalize_label(target.label) == normalize_label(predicted_detection.label),
                )
                for target in ground_truth
            ]
            prediction["best_iou_any_label"] = max(
                (iou for iou, _ in matching_ious),
                default=0.0,
            )
            prediction["best_iou_same_label"] = max(
                (iou for iou, same_label in matching_ious if same_label),
                default=0.0,
            )
        image_results_by_id[image_id] = {
            "image_id": image_id,
            "image_width": image["width"],
            "image_height": image["height"],
            "true_positives": score.true_positives,
            "false_positives": score.false_positives,
            "false_negatives": score.false_negatives,
            "excluded_predictions": score.excluded_predictions,
            "excluded_ground_truth": score.excluded_ground_truth,
            "exact_label_match": score.expected_labels == score.predicted_labels,
            "per_class": {
                label: list(values)
                for label, values in score.per_class.items()
            },
            "ground_truth": [
                {
                    "label": target.label,
                    "box_xyxy": list(target.box),
                }
                for target in ground_truth
            ],
            "predictions": raw_predictions,
            "latency_seconds": latency,
        }
        status = "complete" if len(image_results_by_id) == len(images) else "in_progress"
        write_report(output_path, build_report(status))
        print(
            f"Evaluated {len(image_results_by_id)}/{len(images)} images",
            file=sys.stderr,
            flush=True,
        )
    return build_report("complete")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate image detection accuracy and latency on COCO val2017."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("data/evaluation/coco2017"),
        help="Directory for cached COCO annotations and val2017 images.",
    )
    parser.add_argument(
        "--num-images",
        type=int,
        default=100,
        help="Number of initial validation-shard rows to evaluate.",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=1,
        help="Number of initial predictions excluded from latency measurements.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/coco-val2017.json"),
        help="Path to write the machine-readable JSON report.",
    )
    args = parser.parse_args()
    if args.num_images < 1:
        parser.error("--num-images must be at least 1")
    if args.warmup < 0:
        parser.error("--warmup cannot be negative")
    return args


def main() -> None:
    args = parse_args()
    report = run_evaluation(
        args.dataset_dir,
        args.num_images,
        args.warmup,
        args.output,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"\nSaved evaluation report to {args.output}")


if __name__ == "__main__":
    main()
