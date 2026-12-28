"use strict";

// Update these after verifying the backend contract.
const API_BASE_URL = "http://127.0.0.1:8000";
const PREDICT_ENDPOINT = "/predict";
const MAX_FILE_SIZE = 10 * 1024 * 1024;

const fileInput = document.getElementById("fileInput");
const dropZone = document.getElementById("dropZone");
const uploadPrompt = document.getElementById("uploadPrompt");
const previewContainer = document.getElementById("previewContainer");
const previewImage = document.getElementById("previewImage");
const fileName = document.getElementById("fileName");
const fileSize = document.getElementById("fileSize");

const removeButton = document.getElementById("removeButton");
const analyzeButton = document.getElementById("analyzeButton");
const buttonText = document.getElementById("buttonText");
const buttonArrow = document.getElementById("buttonArrow");
const loadingIndicator = document.getElementById("loadingIndicator");
const errorMessage = document.getElementById("errorMessage");

const emptyResults = document.getElementById("emptyResults");
const resultsContent = document.getElementById("resultsContent");
const predictedClass = document.getElementById("predictedClass");
const confidenceValue = document.getElementById("confidenceValue");
const confidenceBar = document.getElementById("confidenceBar");

const probabilitiesSection =
    document.getElementById("probabilitiesSection");
const probabilityList =
    document.getElementById("probabilityList");

const gradcamSection =
    document.getElementById("gradcamSection");
const gradcamImage =
    document.getElementById("gradcamImage");

let selectedFile = null;
let previewURL = null;
let isAnalyzing = false;

function showError(message) {
    errorMessage.textContent = message;
    errorMessage.hidden = false;
}

function clearError() {
    errorMessage.textContent = "";
    errorMessage.hidden = true;
}

function resetResults() {
    emptyResults.hidden = false;
    resultsContent.hidden = true;
    probabilitiesSection.hidden = true;
    gradcamSection.hidden = true;
    probabilityList.replaceChildren();
    confidenceBar.style.width = "0%";
    gradcamImage.removeAttribute("src");
}

function validateFile(file) {
    const allowedTypes = ["image/jpeg", "image/png"];

    if (!allowedTypes.includes(file.type)) {
        return "Please select a JPG or PNG image.";
    }

    if (file.size === 0) {
        return "This file is empty. Select another image.";
    }

    if (file.size > MAX_FILE_SIZE) {
        return "Image exceeds the 10 MB limit.";
    }

    return null;
}

function handleFile(file) {
    if (isAnalyzing || !file) return;

    clearError();

    const validationError = validateFile(file);

    if (validationError) {
        showError(validationError);
        return;
    }

    if (previewURL) {
        URL.revokeObjectURL(previewURL);
    }

    selectedFile = file;
    previewURL = URL.createObjectURL(file);

    previewImage.src = previewURL;
    fileName.textContent = file.name;
    fileSize.textContent =
        (file.size / (1024 * 1024)).toFixed(2) + " MB";

    uploadPrompt.hidden = true;
    previewContainer.hidden = false;
    removeButton.hidden = false;
    analyzeButton.disabled = false;

    resetResults();
}

function removeFile() {
    if (isAnalyzing) return;

    if (previewURL) {
        URL.revokeObjectURL(previewURL);
    }

    previewURL = null;
    selectedFile = null;

    fileInput.value = "";
    previewImage.removeAttribute("src");

    uploadPrompt.hidden = false;
    previewContainer.hidden = true;
    removeButton.hidden = true;
    analyzeButton.disabled = true;

    clearError();
    resetResults();
}

function setLoading(active) {
    isAnalyzing = active;

    analyzeButton.disabled = active || !selectedFile;
    removeButton.disabled = active;
    fileInput.disabled = active;

    dropZone.classList.toggle("busy", active);
    loadingIndicator.hidden = !active;

    buttonText.textContent = active
        ? "Analyzing..."
        : "Analyze MRI";

    buttonArrow.textContent = active ? "..." : "→";
}

function toProbability(value) {
    const number = Number(value);

    if (!Number.isFinite(number)) return null;

    if (number >= 0 && number <= 1) {
        return number;
    }

    return null;
}

function formatPercent(value) {
    const probability = toProbability(value);

    return probability === null
        ? "Unavailable"
        : (probability * 100).toFixed(2) + "%";
}

function normalizePrediction(data) {
    const prediction =
        data.predicted_class ??
        data.prediction ??
        data.class_name ??
        data.label ??
        data.class;

    const confidence =
        data.confidence ??
        data.confidence_score ??
        data.probability;

    return {
        prediction,
        confidence,
        probabilities:
            data.probabilities ??
            data.class_probabilities ??
            null,
        heatmap:
            data.gradcam ??
            data.gradcam_image ??
            data.heatmap ??
            null
    };
}

function renderProbabilities(probabilities) {
    probabilityList.replaceChildren();

    if (!probabilities ||
        typeof probabilities !== "object") {
        probabilitiesSection.hidden = true;
        return;
    }

    const entries = Object.entries(probabilities)
        .map(([name, value]) => [
            name,
            toProbability(value)
        ])
        .filter(([, value]) => value !== null);

    if (entries.length === 0) {
        probabilitiesSection.hidden = true;
        return;
    }

    entries.sort((a, b) => b[1] - a[1]);

    entries.forEach(([name, value]) => {
        const row = document.createElement("div");
        row.className = "probability-row";

        const label = document.createElement("div");
        label.className = "probability-label";

        const className = document.createElement("span");
        className.textContent = name;

        const percentage = document.createElement("strong");
        percentage.textContent = formatPercent(value);

        label.append(className, percentage);

        const track = document.createElement("div");
        track.className = "progress-track";

        const fill = document.createElement("div");
        fill.className = "progress-fill";
        fill.style.width = (value * 100) + "%";

        track.appendChild(fill);
        row.append(label, track);
        probabilityList.appendChild(row);
    });

    probabilitiesSection.hidden = false;
}

function renderHeatmap(heatmap) {
    gradcamSection.hidden = true;
    gradcamImage.removeAttribute("src");

    if (typeof heatmap !== "string" || !heatmap) {
        return;
    }

    // Only accept inline image data, not arbitrary URLs.
    if (heatmap.startsWith("data:image/")) {
        gradcamImage.src = heatmap;
    } else if (/^[A-Za-z0-9+/=\r\n]+$/.test(heatmap)) {
        gradcamImage.src =
            "data:image/png;base64," +
            heatmap.replace(/\s/g, "");
    } else {
        return;
    }

    gradcamImage.onerror = () => {
        gradcamSection.hidden = true;
    };

    gradcamSection.hidden = false;
}

function renderResults(data) {
    const result = normalizePrediction(data);

    if (typeof result.prediction !== "string") {
        throw new Error(
            "The API responded, but its prediction format " +
            "does not match this frontend. Check the API response."
        );
    }

    predictedClass.textContent = result.prediction;

    const probability = toProbability(result.confidence);

    confidenceValue.textContent =
        formatPercent(result.confidence);

    confidenceBar.style.width =
        probability === null
            ? "0%"
            : (probability * 100) + "%";

    renderProbabilities(result.probabilities);
    renderHeatmap(result.heatmap);

    emptyResults.hidden = true;
    resultsContent.hidden = false;
}

async function analyzeImage() {
    if (!selectedFile || isAnalyzing) return;

    clearError();
    resetResults();
    setLoading(true);

    try {
        const formData = new FormData();
        formData.append("file", selectedFile);

        const response = await fetch(
            API_BASE_URL + PREDICT_ENDPOINT,
            {
                method: "POST",
                body: formData,
                signal: AbortSignal.timeout(120000)
            }
        );

        let data;

        try {
            data = await response.json();
        } catch {
            throw new Error(
                "The API returned a non-JSON response. " +
                "Check the backend endpoint."
            );
        }

        if (!response.ok) {
            const detail = data.detail;

            throw new Error(
                typeof detail === "string"
                    ? detail
                    : "API request failed (HTTP " +
                      response.status + ")."
            );
        }

        renderResults(data);

    } catch (error) {
        if (error.name === "TimeoutError") {
            showError(
                "Inference timed out. The model may " +
                "still be loading. Please try again."
            );
        } else if (error instanceof TypeError) {
            showError(
                "Cannot connect to the prediction API. " +
                "Check that the backend is running at " +
                API_BASE_URL +
                " and allows requests from port 5500."
            );
        } else {
            showError(
                error.message || "Unexpected analysis error."
            );
        }
    } finally {
        setLoading(false);
    }
}

// File selection
fileInput.addEventListener("change", event => {
    handleFile(event.target.files[0]);
});

// Keyboard accessibility
dropZone.addEventListener("keydown", event => {
    if (isAnalyzing) return;

    if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        fileInput.click();
    }
});

// Drag and drop
["dragenter", "dragover"].forEach(eventName => {
    dropZone.addEventListener(eventName, event => {
        event.preventDefault();

        if (!isAnalyzing) {
            dropZone.classList.add("drag-active");
        }
    });
});

["dragleave", "drop"].forEach(eventName => {
    dropZone.addEventListener(eventName, event => {
        event.preventDefault();
        dropZone.classList.remove("drag-active");
    });
});

dropZone.addEventListener("drop", event => {
    if (isAnalyzing) return;

    const file = event.dataTransfer.files[0];
    handleFile(file);
});

// Prevent accidental browser navigation on dropped files.
document.addEventListener("dragover", event => {
    event.preventDefault();
});

document.addEventListener("drop", event => {
    event.preventDefault();
});

removeButton.addEventListener("click", removeFile);
analyzeButton.addEventListener("click", analyzeImage);

window.addEventListener("beforeunload", () => {
    if (previewURL) {
        URL.revokeObjectURL(previewURL);
    }
});
