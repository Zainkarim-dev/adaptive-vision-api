# Image Recognition API

A small FastAPI service that describes images, identifies visible objects, and learns from explicitly corrected examples. BLIP generates captions, Grounding DINO Tiny performs open-vocabulary detection, and EfficientNet-B0 image embeddings power an incremental category-prototype learner. Models use CUDA when available and fall back to CPU. Weights are downloaded the first time they are needed, so initial feedback or classification requests can take longer and require an internet connection.

## Run locally

Use Python 3.10 or newer. From the project root, install the dependencies and start the development server:

```powershell
python -m pip install -r app/requirments.txt
$env:FEEDBACK_API_KEY = [guid]::NewGuid().ToString("N")
python -m uvicorn app.main:app --reload
```

The image recognition interface will be available at <http://localhost:8000>. Interactive API documentation is at <http://localhost:8000/docs>.

## Tests

Install the test client dependency and run the API and feedback-store tests:

```powershell
python -m pip install -r tests/requirements.txt
python -m unittest discover -s tests -v
```

The model pipelines are mocked in these tests, so they run without downloading the captioning or detection checkpoints.

## Run with Docker Compose

With Docker Desktop running, build and start the service from the project root:

```powershell
$env:FEEDBACK_API_KEY = [guid]::NewGuid().ToString("N")
docker compose up --build
```

The service listens on port 8000. Stop it with `Ctrl+C`; to remove the container afterward, run `docker compose down`.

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
	requirments.txt         Python dependencies
compose.yaml              Docker Compose service definition
dockerfile                Container build instructions
```
