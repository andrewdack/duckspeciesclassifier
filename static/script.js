// API Configuration
const API_URL = "http://localhost:8000";

// DOM Elements
const uploadArea = document.getElementById("uploadArea");
const fileInput = document.getElementById("fileInput");
const previewSection = document.getElementById("previewSection");
const previewImage = document.getElementById("previewImage");
const clearBtn = document.getElementById("clearBtn");
const predictBtn = document.getElementById("predictBtn");
const resultsSection = document.getElementById("resultsSection");
const loading = document.getElementById("loading");
const errorMessage = document.getElementById("errorMessage");
const speciesName = document.getElementById("speciesName");
const confidenceFill = document.getElementById("confidenceFill");
const confidenceText = document.getElementById("confidenceText");
const topPredictions = document.getElementById("topPredictions");

// State
let selectedFile = null;

// Event Listeners
uploadArea.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", handleFileSelect);
clearBtn.addEventListener("click", clearImage);
predictBtn.addEventListener("click", predictSpecies);

// Drag and Drop
uploadArea.addEventListener("dragover", (e) => {
    e.preventDefault();
    uploadArea.classList.add("drag-over");
});

uploadArea.addEventListener("dragleave", () => {
    uploadArea.classList.remove("drag-over");
});

uploadArea.addEventListener("drop", (e) => {
    e.preventDefault();
    uploadArea.classList.remove("drag-over");

    const files = e.dataTransfer.files;
    if (files.length > 0) {
        handleFile(files[0]);
    }
});

// File Handling
function handleFileSelect(e) {
    const file = e.target.files[0];
    if (file) {
        handleFile(file);
    }
}

function handleFile(file) {
    // Validate file type
    if (!file.type.startsWith("image/")) {
        showError("Please upload an image file");
        return;
    }

    const tenMB = 10 * 1024 * 1024;
    // Validate file size (10MB)
    if (file.size > tenMB) {
        showError("File size must be less than 10MB");
        return;
    }

    selectedFile = file;

    // Show preview
    const reader = new FileReader();
    reader.onload = (e) => {
        previewImage.src = e.target.result;
        uploadArea.style.display = "none";
        previewSection.style.display = "block";
        predictBtn.disabled = false;
        hideError();
        hideResults();
    };
    reader.readAsDataURL(file);
}

function clearImage() {
    selectedFile = null;
    fileInput.value = "";
    previewImage.src = "";
    uploadArea.style.display = "block";
    previewSection.style.display = "none";
    predictBtn.disabled = true;
    hideResults();
    hideError();
}

// Prediction
async function predictSpecies() {
    if (!selectedFile) return;

    showLoading();
    hideError();
    hideResults();

    const formData = new FormData();
    formData.append("file", selectedFile);

    try {
        const response = await fetch(`${API_URL}/predict`, {
            method: "POST",
            body: formData,
        });

        if (!response.ok) {
            throw new Error(`Server error: ${response.status}`);
        }

        const data = await response.json();
        displayResults(data);
    } catch (error) {
        console.error("Prediction error:", error);
        showError(
            "Failed to predict species. Make sure the server is running.",
        );
    } finally {
        hideLoading();
    }
}

// Display Results
function displayResults(data) {
    // Main prediction
    speciesName.textContent = data.predicted_species;

    const confidence = Math.round(data.confidence * 100);
    confidenceFill.style.width = `${confidence}%`;
    confidenceText.textContent = `${confidence}% Confidence`;

    // Top predictions
    if (data.top_predictions && data.top_predictions.length > 1) {
        topPredictions.innerHTML =
            '<h3 style="margin-bottom: 1rem; font-size: 1.125rem;">Other Possibilities</h3>';

        data.top_predictions.slice(1, 4).forEach((pred) => {
            const item = document.createElement("div");
            item.className = "prediction-item";
            item.innerHTML = `
                <span class="prediction-name">${pred.species}</span>
                <span class="prediction-confidence">${Math.round(pred.probability * 100)}%</span>
            `;
            topPredictions.appendChild(item);
        });
    } else {
        topPredictions.innerHTML = "";
    }

    resultsSection.style.display = "block";
}

// UI State Management
function showLoading() {
    loading.style.display = "block";
}

function hideLoading() {
    loading.style.display = "none";
}

function showError(message) {
    errorMessage.textContent = message;
    errorMessage.style.display = "block";
}

function hideError() {
    errorMessage.style.display = "none";
}

function hideResults() {
    resultsSection.style.display = "none";
}
