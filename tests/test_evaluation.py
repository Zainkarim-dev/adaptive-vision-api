import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pyarrow as pa
import pyarrow.parquet as parquet

import scripts.evaluate_coco as coco_evaluator
from scripts.evaluate_coco import (
    COCO_CLASS_NAMES,
    Detection,
    MetricCounts,
    detection_from_detector_output,
    detection_metrics,
    intersection_over_union,
    load_coco_samples,
    normalize_label,
    score_image,
    summarize_metrics,
)


class CocoEvaluationTests(unittest.TestCase):
    def test_intersection_over_union(self) -> None:
        self.assertAlmostEqual(
            intersection_over_union(
                (0.0, 0.0, 10.0, 10.0),
                (5.0, 5.0, 15.0, 15.0),
            ),
            1 / 7,
        )
        self.assertEqual(
            intersection_over_union(
                (0.0, 0.0, 1.0, 1.0),
                (2.0, 2.0, 3.0, 3.0),
            ),
            0.0,
        )

    def test_matching_requires_same_label_and_iou_threshold(self) -> None:
        score = score_image(
            predictions=[
                Detection("cat", (0.0, 0.0, 10.0, 10.0), 0.9),
                Detection("cat", (0.0, 0.0, 10.0, 10.0), 0.8),
                Detection("dog", (20.0, 20.0, 30.0, 30.0), 0.7),
                Detection("bird", (0.0, 0.0, 10.0, 10.0), 0.6),
            ],
            ground_truth=[
                Detection("cat", (0.0, 0.0, 10.0, 10.0)),
                Detection("dog", (40.0, 40.0, 50.0, 50.0)),
            ],
            supported_labels={"cat", "dog"},
        )

        self.assertEqual(score.true_positives, 1)
        self.assertEqual(score.false_positives, 2)
        self.assertEqual(score.false_negatives, 1)
        self.assertEqual(score.excluded_predictions, 1)
        self.assertEqual(score.per_class["cat"], (1, 1, 0))
        self.assertEqual(score.per_class["dog"], (0, 1, 1))

    def test_metrics_and_exact_label_accuracy_are_aggregated(self) -> None:
        score = score_image(
            predictions=[Detection("cat", (0.0, 0.0, 10.0, 10.0))],
            ground_truth=[Detection("cat", (0.0, 0.0, 10.0, 10.0))],
            supported_labels={"cat"},
        )
        counts = MetricCounts()
        counts.add(score)

        result = summarize_metrics(counts, image_count=1)

        self.assertEqual(result["image_exact_label_accuracy"], 1.0)
        self.assertEqual(result["precision"], 1.0)
        self.assertEqual(result["recall"], 1.0)
        self.assertEqual(result["f1"], 1.0)

    def test_category_aliases_match_service_labels(self) -> None:
        self.assertEqual(normalize_label(" Dining Table "), "table")
        self.assertEqual(
            detection_metrics(1, false_positives=1, false_negatives=2)["recall"],
            1 / 3,
        )

    def test_loads_parquet_image_bytes_and_preserves_xyxy_boxes(self) -> None:
        table = pa.table(
            {
                "image_id": [17],
                "image": [{"bytes": b"image-data", "path": "original.jpg"}],
                "width": [640],
                "height": [480],
                "objects": [
                    {
                        "category": [0, 56],
                        "bbox": [[1.0, 2.0, 4.0, 6.0], [5.0, 6.0, 12.0, 14.0]],
                    }
                ],
            }
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            parquet_path = root / "sample.parquet"
            parquet.write_table(table, parquet_path)

            images, annotations, annotation_count = load_coco_samples(
                parquet_path,
                root / "images",
                image_count=1,
            )

            self.assertEqual(
                images,
                [
                    {
                        "id": 17,
                        "file_name": "000000000017.jpg",
                        "width": 640,
                        "height": 480,
                    }
                ],
            )
            self.assertEqual(
                (root / "images" / "000000000017.jpg").read_bytes(),
                b"image-data",
            )
            self.assertEqual(annotation_count, 2)
            self.assertEqual(
                [item.label for item in annotations[17]],
                [COCO_CLASS_NAMES[0], COCO_CLASS_NAMES[56]],
            )
            self.assertEqual(annotations[17][0].box, (1.0, 2.0, 4.0, 6.0))

    def test_rejects_annotations_outside_the_mirrored_image_dimensions(self) -> None:
        table = pa.table(
            {
                "image_id": [139],
                "image": [{"bytes": b"image-data", "path": "original.jpg"}],
                "width": [640],
                "height": [426],
                "objects": [
                    {
                        "category": [0],
                        "bbox": [[557.21, 209.19, 1195.77, 497.11]],
                    }
                ],
            }
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            parquet_path = Path(temporary_directory) / "sample.parquet"
            parquet.write_table(table, parquet_path)

            with self.assertRaisesRegex(
                ValueError,
                "coordinate scales do not match",
            ):
                load_coco_samples(
                    parquet_path,
                    Path(temporary_directory) / "images",
                    image_count=1,
                )

    def test_detector_output_is_converted_to_scoring_detection(self) -> None:
        detection = detection_from_detector_output(
            {
                "label": "cat",
                "score": 0.9,
                "box": {"xmin": 1, "ymin": 2, "xmax": 8, "ymax": 9},
            }
        )

        self.assertEqual(detection, Detection("cat", (1.0, 2.0, 8.0, 9.0), 0.9))

    def test_partial_report_resumes_without_rerunning_completed_images(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            images_dir = root / "coco" / "val2017"
            images_dir.mkdir(parents=True)
            (images_dir / "one.jpg").write_bytes(b"one")
            (images_dir / "two.jpg").write_bytes(b"two")
            samples = [
                {"id": 101, "file_name": "one.jpg", "width": 24, "height": 24},
                {"id": 102, "file_name": "two.jpg", "width": 24, "height": 24},
            ]
            annotations = {
                101: [Detection("person", (0.0, 0.0, 10.0, 10.0))],
                102: [],
            }
            output_path = root / "report.json"
            common_patches = (
                patch.object(
                    coco_evaluator,
                    "ensure_parquet",
                    return_value=root / "fixture.parquet",
                ),
                patch.object(
                    coco_evaluator,
                    "load_coco_samples",
                    return_value=(samples, annotations, 1),
                ),
                patch.object(
                    coco_evaluator.classifier,
                    "_decode_image",
                    side_effect=lambda content: content,
                ),
                patch.object(coco_evaluator.classifier, "_load_models"),
            )
            failing_detector = Mock(side_effect=[[], RuntimeError("simulated stop")])
            with (
                common_patches[0],
                common_patches[1],
                common_patches[2],
                common_patches[3],
                patch.object(
                    coco_evaluator.classifier,
                    "detector",
                    failing_detector,
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "simulated stop"):
                    coco_evaluator.run_evaluation(
                        root / "coco",
                        image_count=2,
                        warmup_count=0,
                        output_path=output_path,
                    )

            partial_report = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(partial_report["status"], "in_progress")
            self.assertEqual(partial_report["dataset"]["images_evaluated"], 1)
            saved_image = partial_report["image_results"][0]
            self.assertEqual(saved_image["image_width"], 24)
            self.assertEqual(saved_image["image_height"], 24)
            self.assertEqual(saved_image["ground_truth"][0]["box_xyxy"], [0.0, 0.0, 10.0, 10.0])
            self.assertEqual(saved_image["predictions"], [])

            resumed_detector = Mock(return_value=[])
            with (
                common_patches[0],
                common_patches[1],
                common_patches[2],
                common_patches[3],
                patch.object(
                    coco_evaluator.classifier,
                    "detector",
                    resumed_detector,
                ),
            ):
                report = coco_evaluator.run_evaluation(
                    root / "coco",
                    image_count=2,
                    warmup_count=0,
                    output_path=output_path,
                )

            self.assertEqual(resumed_detector.call_count, 1)
            self.assertEqual(report["status"], "complete")
            self.assertEqual(report["dataset"]["images_evaluated"], 2)
            self.assertEqual(report["accuracy"]["false_negatives"], 1)
            self.assertEqual(report["accuracy"]["image_exact_label_accuracy"], 0.5)
            self.assertEqual(
                resumed_detector.call_args.kwargs["batch_size"],
                coco_evaluator.DETECTION_INFERENCE_BATCH_SIZE,
            )


if __name__ == "__main__":
    unittest.main()
