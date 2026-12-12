import logging
import os
import secrets
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile, status
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from app.schemas.prediction import (
    FeedbackCategoriesResponse,
    FeedbackCategory,
    FeedbackResponse,
    HealthResponse,
    LearnedCategory,
    PredictionResponse,
)
from app.services.classifier import classifier
from app.services.feedback_store import feedback_store

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

MAX_UPLOAD_SIZE = 10 * 1024 * 1024
MAX_CANDIDATE_LABELS = 50
ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp"}
FEEDBACK_API_KEY = os.getenv("FEEDBACK_API_KEY")


def require_feedback_api_key(
    x_feedback_api_key: str | None = Header(default=None),
) -> None:
    if not FEEDBACK_API_KEY:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Feedback collection is disabled until FEEDBACK_API_KEY is configured.",
        )
    if not x_feedback_api_key or not secrets.compare_digest(
        FEEDBACK_API_KEY,
        x_feedback_api_key,
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="A valid X-Feedback-API-Key header is required.",
        )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await run_in_threadpool(feedback_store.initialize)
    logger.info("Image recognition API is ready")
    yield
    logger.info("Shutting down the application")


app = FastAPI(
    title="Image Recognition API",
    description="Describe images and identify visible objects.",
    version="1.0.0",
    lifespan=lifespan,
)
STATIC_DIRECTORY = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIRECTORY), name="static")


@app.get("/", include_in_schema=False)
async def frontend():
    return FileResponse(STATIC_DIRECTORY / "index.html")


async def read_image_upload(file: UploadFile) -> bytes:
    if file.content_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported image type. Use JPEG, PNG, or WebP.",
        )

    image_bytes = await file.read(MAX_UPLOAD_SIZE + 1)
    if not image_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )
    if len(image_bytes) > MAX_UPLOAD_SIZE:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail="Uploaded file exceeds the 10 MB limit.",
        )
    return image_bytes


def normalize_labels(labels: list[str], *, required: bool) -> list[str]:
    if len(labels) > MAX_CANDIDATE_LABELS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Provide no more than {MAX_CANDIDATE_LABELS} labels.",
        )

    normalized_labels: list[str] = []
    seen_labels: set[str] = set()
    for label in labels:
        normalized = " ".join(label.split())
        if not normalized or len(normalized) > 80:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Labels must be non-empty and 80 characters or fewer.",
            )
        label_key = normalized.casefold()
        if label_key not in seen_labels:
            seen_labels.add(label_key)
            normalized_labels.append(normalized)

    if required and not normalized_labels:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provide at least one label.",
        )
    return normalized_labels


@app.get("/health", response_model=HealthResponse, summary="Check API health")
async def health_check():
    return HealthResponse(
        status="healthy",
        model_loaded=classifier.model_loaded,
        device_used=str(classifier.device),
    )


@app.post(
    "/classify",
    response_model=PredictionResponse,
    summary="Describe an image and detect objects",
)
async def classify_image(
    file: UploadFile = File(...),
    labels: list[str] | None = Form(default=None),
):
    image_bytes = await read_image_upload(file)
    candidate_labels = normalize_labels(labels or [], required=False)

    try:
        feedback_labels = await run_in_threadpool(feedback_store.get_active_labels)
        learned_categories = []
        if feedback_labels:
            embedding = await run_in_threadpool(classifier.embed, image_bytes)
            learned_categories = await run_in_threadpool(
                feedback_store.find_similar_categories,
                embedding,
            )
        learned_labels = [category["label"] for category in learned_categories]
        detection_labels = list(
            dict.fromkeys([*feedback_labels, *learned_labels, *candidate_labels])
        )
        prediction = await run_in_threadpool(
            classifier.predict,
            image_bytes,
            detection_labels,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.exception("Image classification failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Image classification failed.",
        ) from exc

    return PredictionResponse(
        **prediction,
        learned_categories=[
            LearnedCategory(**category)
            for category in learned_categories
        ],
        device_used=str(classifier.device),
    )


@app.post(
    "/feedback",
    response_model=FeedbackResponse,
    summary="Submit corrected image labels",
    dependencies=[Depends(require_feedback_api_key)],
)
async def submit_feedback(
    file: UploadFile = File(...),
    labels: list[str] = Form(...),
):
    image_bytes = await read_image_upload(file)
    normalized_labels = normalize_labels(labels, required=True)

    try:
        await run_in_threadpool(classifier.validate_image, image_bytes)
        embedding = await run_in_threadpool(classifier.embed, image_bytes)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    result = await run_in_threadpool(
        feedback_store.record,
        image_bytes,
        normalized_labels,
        embedding,
    )
    return FeedbackResponse(
        accepted=True,
        example_id=result["example_id"],
        labels_added=normalized_labels,
        total_examples=result["total_examples"],
        total_categories=result["total_categories"],
    )


@app.get(
    "/feedback/categories",
    response_model=FeedbackCategoriesResponse,
    summary="List feedback categories",
    dependencies=[Depends(require_feedback_api_key)],
)
async def list_feedback_categories():
    summary = await run_in_threadpool(feedback_store.get_summary)
    return FeedbackCategoriesResponse(
        total_examples=summary["total_examples"],
        total_categories=summary["total_categories"],
        categories=[
            FeedbackCategory(**category)
            for category in summary["categories"]
        ],
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)