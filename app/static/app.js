const imageInput = document.querySelector("#image-input");
const dropzone = document.querySelector("#dropzone");
const dropEmpty = document.querySelector("#drop-empty");
const previewWrap = document.querySelector("#preview-wrap");
const imagePreview = document.querySelector("#image-preview");
const fileName = document.querySelector("#file-name");
const fileSize = document.querySelector("#file-size");
const analyzeButton = document.querySelector("#analyze-button");
const labelsInput = document.querySelector("#search-labels");
const labelCount = document.querySelector("#label-count");
const resultsColumn = document.querySelector(".results-column");
const resultsEmpty = document.querySelector("#results-empty");
const loadingState = document.querySelector("#loading-state");
const errorState = document.querySelector("#error-state");
const resultsContent = document.querySelector("#results-content");
const captionText = document.querySelector("#caption-text");
const objectList = document.querySelector("#object-list");
const objectCount = document.querySelector("#object-count");
const learnedBlock = document.querySelector("#learned-block");
const learnedList = document.querySelector("#learned-list");
const resultDevice = document.querySelector("#result-device");
const resultSummary = document.querySelector("#result-summary");
const teachToggle = document.querySelector("#teach-toggle");
const feedbackForm = document.querySelector("#feedback-form");
const feedbackClose = document.querySelector("#feedback-close");
const feedbackLabels = document.querySelector("#feedback-labels");
const feedbackKey = document.querySelector("#feedback-key");
const feedbackMessage = document.querySelector("#feedback-message");
const feedbackSubmit = document.querySelector("#feedback-submit");

let selectedFile = null;
let currentObjectUrl = null;
let previousResults = null;

function formatBytes(bytes) {
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function parseLabels(value) {
  return [...new Set(value.split(",").map((label) => label.trim()).filter(Boolean))];
}

function setFeedbackMessage(text, type = "") {
  feedbackMessage.textContent = text;
  feedbackMessage.className = `feedback-message${type ? ` is-${type}` : ""}`;
}

function chooseFile(file) {
  if (!file) return;
  const allowedTypes = ["image/jpeg", "image/png", "image/webp"];
  if (!allowedTypes.includes(file.type)) {
    showError("Choose a JPEG, PNG, or WebP image.");
    return;
  }
  if (file.size > 10 * 1024 * 1024) {
    showError("This image is larger than the 10 MB upload limit.");
    return;
  }

  selectedFile = file;
  if (currentObjectUrl) URL.revokeObjectURL(currentObjectUrl);
  currentObjectUrl = URL.createObjectURL(file);
  imagePreview.src = currentObjectUrl;
  imagePreview.alt = `Preview of ${file.name}`;
  dropEmpty.hidden = true;
  previewWrap.hidden = false;
  fileName.textContent = file.name.toUpperCase();
  fileSize.textContent = formatBytes(file.size);
  analyzeButton.disabled = false;
  showEmpty();
  previousResults = null;
  feedbackForm.hidden = true;
  setFeedbackMessage("");
  feedbackLabels.value = "";
}

function showEmpty() {
  resultsEmpty.hidden = false;
  loadingState.hidden = true;
  errorState.hidden = true;
  resultsContent.hidden = true;
  resultsColumn.setAttribute("aria-busy", "false");
  resultDevice.textContent = "AWAITING ANALYSIS";
}

function showError(message) {
  errorState.textContent = message;
  errorState.hidden = false;
  loadingState.hidden = true;
  resultsEmpty.hidden = true;
  resultsContent.hidden = true;
  resultsColumn.setAttribute("aria-busy", "false");
  resultDevice.textContent = "REQUEST FAILED";
}

function showLoading() {
  resultsEmpty.hidden = true;
  errorState.hidden = true;
  resultsContent.hidden = true;
  loadingState.hidden = false;
  resultsColumn.setAttribute("aria-busy", "true");
  resultDevice.textContent = "ANALYZING";
}

async function readError(response) {
  try {
    const body = await response.json();
    return body.detail || `Request failed (${response.status}).`;
  } catch {
    return `Request failed (${response.status}).`;
  }
}

function renderObjects(objects) {
  objectList.replaceChildren();
  objectCount.textContent = String(objects.length).padStart(2, "0");
  if (!objects.length) {
    const message = document.createElement("p");
    message.className = "no-objects";
    message.textContent = "No objects crossed the current confidence threshold.";
    objectList.append(message);
    return;
  }

  objects.forEach((object, index) => {
    const row = document.createElement("div");
    row.className = "object-row";
    row.style.animationDelay = `${Math.min(index * 45, 360)}ms`;

    const number = document.createElement("span");
    number.className = "object-index";
    number.textContent = String(index + 1).padStart(2, "0");

    const name = document.createElement("span");
    name.className = "object-name";
    name.textContent = object.label;
    name.title = object.label;

    const track = document.createElement("span");
    track.className = "confidence-track";
    const fill = document.createElement("span");
    fill.style.width = `${Math.max(0, Math.min(100, object.confidence * 100))}%`;
    track.append(fill);

    const score = document.createElement("span");
    score.className = "object-score";
    score.textContent = `${Math.round(object.confidence * 100)}%`;

    row.append(number, name, track, score);
    objectList.append(row);
  });
}

function renderLearnedCategories(categories) {
  learnedList.replaceChildren();
  learnedBlock.hidden = categories.length === 0;
  categories.forEach((category, index) => {
    const pill = document.createElement("span");
    pill.className = "learned-pill";
    pill.style.animationDelay = `${Math.min(index * 55, 300)}ms`;
    pill.append(document.createTextNode(category.label));
    const score = document.createElement("strong");
    score.textContent = `${Math.round(category.similarity * 100)}%`;
    pill.append(score);
    learnedList.append(pill);
  });
}

function renderResults(result) {
  captionText.textContent = result.caption;
  renderObjects(result.objects || []);
  renderLearnedCategories(result.learned_categories || []);
  resultDevice.textContent = `${String(result.device_used || "UNKNOWN").toUpperCase()} · COMPLETE`;
  resultSummary.textContent = `${result.objects?.length || 0} OBJECT${result.objects?.length === 1 ? "" : "S"} FOUND`;
  resultsEmpty.hidden = true;
  loadingState.hidden = true;
  errorState.hidden = true;
  resultsContent.hidden = false;
  resultsColumn.setAttribute("aria-busy", "false");
}

async function analyzeImage() {
  if (!selectedFile || analyzeButton.disabled) return;
  const labels = parseLabels(labelsInput.value);
  if (labels.length > 50) {
    showError("Use 50 labels or fewer.");
    return;
  }

  const body = new FormData();
  body.append("file", selectedFile);
  labels.forEach((label) => body.append("labels", label));
  analyzeButton.disabled = true;
  analyzeButton.querySelector("span").textContent = "Analyzing";
  showLoading();

  try {
    const response = await fetch("/classify", { method: "POST", body });
    if (!response.ok) throw new Error(await readError(response));
    previousResults = await response.json();
    renderResults(previousResults);
  } catch (error) {
    showError(error.message || "The image could not be analyzed. Please try again.");
  } finally {
    analyzeButton.disabled = !selectedFile;
    analyzeButton.querySelector("span").textContent = "Analyze image";
  }
}

async function submitFeedback(event) {
  event.preventDefault();
  if (!selectedFile) return;
  const labels = parseLabels(feedbackLabels.value);
  if (!labels.length || labels.length > 50) {
    setFeedbackMessage("Add between 1 and 50 corrected labels.", "error");
    return;
  }
  if (!feedbackKey.value.trim()) {
    setFeedbackMessage("Enter the configured feedback key.", "error");
    feedbackKey.focus();
    return;
  }

  const body = new FormData();
  body.append("file", selectedFile);
  labels.forEach((label) => body.append("labels", label));
  feedbackSubmit.disabled = true;
  setFeedbackMessage("Saving this labeled example…");

  try {
    const response = await fetch("/feedback", {
      method: "POST",
      headers: { "X-Feedback-API-Key": feedbackKey.value.trim() },
      body,
    });
    if (!response.ok) throw new Error(await readError(response));
    const result = await response.json();
    setFeedbackMessage(`Saved. ${result.total_categories} categories now have visual examples.`, "success");
    feedbackKey.value = "";
  } catch (error) {
    setFeedbackMessage(error.message || "Feedback could not be saved.", "error");
  } finally {
    feedbackSubmit.disabled = false;
  }
}

imageInput.addEventListener("change", () => chooseFile(imageInput.files?.[0]));
dropzone.addEventListener("click", () => imageInput.click());
dropzone.addEventListener("dragover", (event) => {
  event.preventDefault();
  dropzone.classList.add("is-over");
});
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("is-over"));
dropzone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropzone.classList.remove("is-over");
  chooseFile(event.dataTransfer?.files?.[0]);
});
analyzeButton.addEventListener("click", analyzeImage);
labelsInput.addEventListener("input", () => {
  labelCount.textContent = `${parseLabels(labelsInput.value).length} / 50`;
});
teachToggle.addEventListener("click", () => {
  feedbackForm.hidden = !feedbackForm.hidden;
  if (!feedbackForm.hidden) {
    feedbackLabels.value = parseLabels(labelsInput.value).join(", ");
    feedbackLabels.focus();
  }
});
feedbackClose.addEventListener("click", () => { feedbackForm.hidden = true; });
feedbackForm.addEventListener("submit", submitFeedback);

document.addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "o") {
    event.preventDefault();
    imageInput.click();
  }
});

fetch("/health")
  .then((response) => response.ok ? response.json() : Promise.reject())
  .then((health) => {
    document.querySelector("#service-status").textContent = health.model_loaded ? "MODELS READY" : "SERVICE READY";
  })
  .catch(() => {
    document.querySelector("#service-status").textContent = "SERVICE OFFLINE";
  });
