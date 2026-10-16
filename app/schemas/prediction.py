from pydantic import BaseModel,Field 


class BoundingBox(BaseModel):
    xmin: float
    ymin: float
    xmax: float
    ymax: float


class DetectedObject(BaseModel):
    label: str = Field(..., description="Detected object category")
    confidence: float = Field(..., ge=0.0, le=1.0)
    box: BoundingBox


class LearnedCategory(BaseModel):
    label: str = Field(..., description="Category learned from corrected examples")
    similarity: float = Field(..., ge=-1.0, le=1.0)
    examples: int = Field(..., ge=1, description="Number of feedback examples for this category")


class PredictionResponse(BaseModel):
    caption: str = Field(..., description="Short description of the image")
    objects: list[DetectedObject] = Field(..., description="Objects detected in the image")
    learned_categories: list[LearnedCategory] = Field(
        default_factory=list,
        description="Feedback categories with visually similar examples",
    )
    device_used: str = Field(..., description="Device used for inference")


class HealthResponse(BaseModel):
    status: str = Field(..., description="Service status")
    model_loaded: bool = Field(..., description="Whether the model is loaded")
    device_used: str = Field(..., description="Device used for inference")


class FeedbackResponse(BaseModel):
    accepted: bool
    example_id: int
    labels_added: list[str]
    total_examples: int
    total_categories: int


class FeedbackCategory(BaseModel):
    label: str
    feedback_count: int


class FeedbackCategoriesResponse(BaseModel):
    total_examples: int
    total_categories: int
    categories: list[FeedbackCategory]