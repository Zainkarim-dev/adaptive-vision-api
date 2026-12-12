# Image Recognition API

A small FastAPI service that describes images, identifies visible objects, and learns from explicitly corrected examples. BLIP generates captions, Grounding DINO Tiny performs open-vocabulary detection, and EfficientNet-B0 image embeddings power an incremental category-prototype learner. Models use CUDA when available and fall back to CPU. Weights are downloaded the first time they are needed, so initial feedback or classification requests can take longer and require an internet connection.

## Run locally

Use Python 3.11 or newer and install [uv](https://docs.astral.sh/uv/). From the project root, install the locked dependencies and start the development server:

```powershell
uv sync --locked --group dev
$env:FEEDBACK_API_KEY = [guid]::NewGuid().ToString("N")
uv run --locked python -m uvicorn app.main:app --reload
```

The image recognition interface will be available at <http://localhost:8000>. Interactive API documentation is at <http://localhost:8000/docs>.
`FEEDBACK_API_KEY` enables the protected feedback endpoints; without it, feedback collection is disabled. `FEEDBACK_DB_PATH` defaults to `data/feedback.sqlite3`. See `.env.example` for the available environment variables. For Docker Compose, copy it to `.env` and replace the example API key.

## Tests

The test and development tools are included in the `dev` dependency group:

```powershell
uv run --locked python -m unittest discover -s tests -v
uv run --locked ruff check app scripts tests main.py
uv run --locked pyright app scripts tests
uv run --locked pip-audit
```

The model pipelines are mocked in these tests, so they run without downloading the captioning or detection checkpoints.

## Model evaluation

Run the opt-in COCO evaluation to measure object-detection accuracy and inference performance on the first 100 COCO 2017 validation images:

```powershell
uv run --locked --group dev --group evaluation python -m scripts.evaluate_coco --num-images 100 --warmup 0 --dataset-dir data/evaluation/coco2017 --output reports/coco-val2017-100.json
```

The evaluator downloads and caches a pinned COCO validation Parquet shard from the [Hugging Face COCO mirror](https://huggingface.co/datasets/detection-datasets/coco) (about 404 MB), then extracts only the selected images. Model weights may also be downloaded on first use. The command skips the unscored warmup inference; the first measured prediction may include cold-start overhead. Candidate-label inference is batched in groups of eight to reduce CPU overhead. A JSON checkpoint is written after each image, and rerunning with the same configuration resumes completed images. The report includes box-matched precision, recall, F1, image-level exact-label accuracy, and detector-only mean/p50/p95 latency and throughput; caption generation is excluded from latency. Box matching uses IoU 0.5. The detector is queried only for COCO classes with a direct equivalent among the service's default labels; the report lists the queried labels and coverage. The mirror stores ground-truth boxes in absolute `xyxy` coordinates; the evaluator validates they fit each image. The mirror does not expose crowd flags. This is a fixed-threshold subset benchmark, not official COCO mAP, and it does not score captions.

To inspect raw predictions and matching overlap for the first image, run:

```powershell
uv run --locked --group dev --group evaluation python -m scripts.evaluate_coco --num-images 1 --warmup 0 --dataset-dir data/evaluation/coco2017 --output reports/coco-diagnostic-image-139.json
```

Each evaluated image stores detector labels, confidence scores, pixel-coordinate boxes, image dimensions, COCO ground-truth boxes, and best IoU with any label and with the same label. The diagnostic report uses a separate output file so it does not alter or reset the 100-image checkpoint.

## Run with Docker Compose

With Docker Desktop running, build and start the service from the project root:

`requirements.txt` is generated from `uv.lock` for the container build. After changing dependencies, refresh both files with:

```powershell
uv lock
uv export --locked --no-dev --format requirements-txt --output-file requirements.txt
```

```powershell
Copy-Item .env.example .env
docker compose up --build
```

The service listens on port 8000. Compose reads `.env` automatically. Stop it with `Ctrl+C`; to remove the container afterward, run `docker compose down`.

## Routes

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Reports service and model status. |
| `POST` | `/classify` | Accepts a JPEG, PNG, or WebP image and returns a caption with detected objects. Optional repeated `labels` form fields customize what the detector searches for. |
| `POST` | `/feedback` | Stores an image with corrected labels and updates visual prototypes used by future requests. Requires the feedback API key. |
| `GET` | `/feedback/categories` | Lists categories submitted through feedback and their example counts. |

Without custom labels, the detector searches a broad list of people, animals, vehicles, household items, food, devices, and outdoor categories. To search for different objects, send one or more `labels` fields with the image. Up to 50 labels are accepted per request. The model is open-vocabulary, but it can only search for concepts described by its candidate labels and does not guarantee that every object or image will be recognized correctly. Results depend on the prompt, model, and image quality.

A successful response looks like this:

```json
{
	"caption": "A person riding a bicycle along a road.",
	"objects": [
		{
			"label": "bicycle",
			"confidence": 0.98,
			"box": {
				"xmin": 44.2,
				"ymin": 18.7,
				"xmax": 402.6,
				"ymax": 511.3
			}
		}
	],
	"learned_categories": [
		{
			"label": "bicycle",
			"similarity": 0.91,
			"examples": 4
		}
	],
	"device_used": "cpu"
}
```

The caption model can describe a wider range of scenes than the detector can label. The detector may miss small, obscured, or unusual items. CPU inference can be slow; a CUDA-capable GPU is recommended for regular use.

For upload requests, send the image in a form field named `file`. For example:

```powershell
curl.exe -X POST "http://localhost:8000/classify" -F "file=@photo.jpg"
```

To search for specific items, repeat the `labels` field:

```powershell
curl.exe -X POST "http://localhost:8000/classify" -F "file=@photo.jpg" -F "labels=coffee machine" -F "labels=red mug" -F "labels=person"
```

To correct or extend the detector's categories, submit an image with its known labels:

```powershell
curl.exe -X POST "http://localhost:8000/feedback" -H "X-Feedback-API-Key: $env:FEEDBACK_API_KEY" -F "file=@photo.jpg" -F "labels=espresso machine" -F "labels=ceramic mug"
```

Feedback is opt-in and requires the `X-Feedback-API-Key` header. `/feedback` stores the image, corrected labels, and image embedding in SQLite; ordinary `/classify` uploads are not retained. For each submitted label, the app updates a running mean of its normalized EfficientNet embeddings. Later uploads compare their embeddings with these prototypes; matches at or above cosine similarity `0.85` appear as `learned_categories` and are also sent to Grounding DINO as candidate labels. The 50 most frequent feedback categories are included as candidates even when there is no close visual match. This is incremental few-shot prototype learning: category representations update immediately without retraining model weights. Accurate, varied feedback improves these prototypes; the saved examples can also support a separate fine-tuning process. Locally the database is `data/feedback.sqlite3`; Docker Compose keeps it in the `feedback-data` volume. The database file is excluded from version control.

## Project layout

```text
app/
	main.py                 FastAPI application and routes
	schemas/prediction.py   API response models
	services/classifier.py  Captioning and object detection models
pyproject.toml            Runtime and development dependencies/tool configuration
uv.lock                   Cross-platform dependency lock
requirements.txt           Locked runtime dependencies for the container
compose.yaml               Docker Compose service definition
dockerfile                 Container build instructions
```
