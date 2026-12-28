"use strict";

// Update these after verifying the backend contract.
const API_BASE_URL = "http://127.0.0.1:8001";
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
    if (value === null || value === undefined) return null;

    const number = Number(value);

    if (!Number.isFinite(number) || number < 0) return null;

    if (number <= 1) return number;
    if (number <= 100) return number / 100;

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
    // Heatmap and overlay are displayed together in the Grad-CAM panel.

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


// NEUROSCAN_GRADCAM_REPORT

(function () {

    let latestAnalysis = null;

    const originalFetch = window.fetch.bind(window);

    function normalizeImage(value) {
        if (!value || typeof value !== "string") {
            return null;
        }

        if (
            value.startsWith("data:image/") ||
            value.startsWith("http://") ||
            value.startsWith("https://")
        ) {
            return value;
        }

        return "data:image/png;base64," + value;
    }

    function percent(value) {
        const number = Number(value);

        if (!Number.isFinite(number)) {
            return "N/A";
        }

        return (
            number <= 1 ? number * 100 : number
        ).toFixed(2) + "%";
    }

    function makeElement(tag, text) {
        const element = document.createElement(tag);

        if (text !== undefined) {
            element.textContent = text;
        }

        return element;
    }

    function getPanel() {

        let panel = document.getElementById(
            "neuroscan-gradcam-panel"
        );

        if (panel) return panel;

        panel = makeElement("section");

        panel.id = "neuroscan-gradcam-panel";

        panel.style.cssText = [
            "margin-top:24px",
            "padding:20px",
            "border:1px solid #24445a",
            "border-radius:18px",
            "background:#0b1929",
            "color:#e5eef8",
            "display:none"
        ].join(";");

        const headings = Array.from(
            document.querySelectorAll("h1,h2,h3,h4")
        );

        const resultHeading = headings.find(
            h => h.textContent.trim().toLowerCase()
                .includes("analysis results")
        );

        const target = resultHeading
            ? resultHeading.closest("section,article") ||
              resultHeading.parentElement
            : document.body;

        target.appendChild(panel);

        return panel;
    }

    function downloadReport() {

        if (!latestAnalysis) return;

        const result = latestAnalysis;

        const probabilities = result.probabilities || {};

        let report =
            "NEUROSCAN AI - MRI ANALYSIS REPORT\n" +
            "===================================\n\n" +
            "Research use only\n\n" +
            "File: " + (result.filename || "MRI image") + "\n" +
            "Predicted class: " +
                (result.prediction ||
                 result.predicted_class ||
                 "Unknown") + "\n" +
            "Confidence: " +
                percent(result.confidence) + "\n\n" +
            "CLASS PROBABILITIES\n" +
            "-------------------\n";

        Object.entries(probabilities).forEach(
            ([name, value]) => {
                report += name + ": " +
                    percent(value) + "\n";
            }
        );

        report +=
            "\nExplainability: Grad-CAM\n" +
            "Model: ResNet50\n\n" +
            "Disclaimer: Model output is not a " +
            "medical diagnosis.\n";

        const blob = new Blob(
            [report],
            { type: "text/plain" }
        );

        const url = URL.createObjectURL(blob);

        const link = document.createElement("a");

        link.href = url;
        link.download = "NeuroScan_Analysis_Report.txt";

        document.body.appendChild(link);
        link.click();
        link.remove();

        URL.revokeObjectURL(url);
    }

    function renderGradCAM(result) {

        latestAnalysis = result;

        const panel = getPanel();

        panel.replaceChildren();
        panel.style.display = "block";

        const heading = makeElement(
            "h3",
            "03 / Grad-CAM Explainability"
        );

        heading.style.cssText =
            "font-size:20px;margin:0 0 10px;color:#36d8bb";

        panel.appendChild(heading);

        const description = makeElement(
            "p",
            "Highlighted regions show areas influencing " +
            "the model's predicted class."
        );

        description.style.cssText =
            "font-size:13px;color:#9caec5;margin-bottom:18px";

        panel.appendChild(description);

        const imageGrid = makeElement("div");

        imageGrid.style.cssText =
            "display:grid;" +
            "grid-template-columns:repeat(auto-fit,minmax(180px,1fr));" +
            "gap:16px";

        const images = [
            ["Grad-CAM Heatmap", result.heatmap],
            ["MRI + Grad-CAM Overlay", result.overlay]
        ];

        let imageCount = 0;

        images.forEach(([label, value]) => {

            const source = normalizeImage(value);

            if (!source) return;

            imageCount++;

            const figure = makeElement("figure");

            figure.style.cssText =
                "margin:0;text-align:center";

            const image = makeElement("img");

            image.src = source;
            image.alt = label;

            image.style.cssText =
                "width:100%;max-width:320px;" +
                "aspect-ratio:1/1;object-fit:contain;" +
                "border-radius:12px;background:#000;" +
                "border:1px solid #24445a";

            const caption = makeElement(
                "figcaption",
                label
            );

            caption.style.cssText =
                "font-size:13px;margin-top:8px;" +
                "color:#a9bed5";

            figure.appendChild(image);
            figure.appendChild(caption);

            imageGrid.appendChild(figure);
        });

        if (imageCount > 0) {

            panel.appendChild(imageGrid);

        } else {

            const warning = makeElement(
                "p",
                "No heatmap was returned by the API."
            );

            warning.style.color = "#fbbf24";

            panel.appendChild(warning);
        }

        const disclaimer = makeElement(
            "p",
            "Research use only. Heatmaps are not " +
            "tumor segmentation or medical diagnoses."
        );

        disclaimer.style.cssText =
            "font-size:12px;color:#f5c17b;margin-top:16px";

        panel.appendChild(disclaimer);

        const button = makeElement(
            "button",
            "↓ Download Analysis Report"
        );

        button.type = "button";

        button.style.cssText = [
            "margin-top:14px",
            "width:100%",
            "padding:14px",
            "border:0",
            "border-radius:12px",
            "background:linear-gradient(90deg,#36d8bb,#60cde8)",
            "color:#071727",
            "font-weight:700",
            "font-size:14px",
            "cursor:pointer"
        ].join(";");

        button.addEventListener("click", downloadReport);

        panel.appendChild(button);
    }

    // Inspect prediction responses without consuming
    // the response needed by the existing frontend.
    window.fetch = async function (...args) {

        const response = await originalFetch(...args);

        try {

            const request = args[0];

            const url =
                typeof request === "string"
                    ? request
                    : request.url;

            if (
                response.ok &&
                url &&
                url.split("?")[0].endsWith("/predict")
            ) {

                const result =
                    await response.clone().json();

                renderGradCAM(result);
            }

        } catch (error) {

            console.error(
                "Grad-CAM frontend:",
                error
            );
        }

        return response;
    };

    document.addEventListener(
        "DOMContentLoaded",
        getPanel
    );

})();
