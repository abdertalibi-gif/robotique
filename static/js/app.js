// RobotVision AI v3.0 - Frontend JavaScript
// Gère les sources (image, vidéo, caméra), le seuil de confiance, les appels
// API, la comparaison original/annoté, les exports et les statistiques.
//
// Principe de transparence : le frontend affiche exactement le score fourni
// par le backend (probabilité DNN, score SVM ou « Score non disponible »).
// Il ne fabrique jamais de pourcentage.

"use strict";

const AppState = {
    imageLoaded: false,
    imageName: null,
    cameraRunning: false,
    videoRunning: false,
    continuous: false,
    cameraStream: null,
    videoObjectUrl: null,
    sourceType: null,          // "image" | "video" | "camera" | null
    sourceDataUrl: null,       // image d'origine (non annotée)
    annotatedDataUrl: null,    // dernière image annotée reçue du serveur
    lastDetections: [],
    lastResult: null,
    busy: false,
    continuousTimer: null,
    modelInfo: null,
    fps: 0,
    fpsRaf: null,
    fpsFrames: 0,
    fpsStart: 0,
    history: [],
    totalAnalyses: 0,
    totalDetections: 0,
    totalElapsed: 0,
};

const DOM = {
    fileInput: document.getElementById("file-input"),
    videoInput: document.getElementById("video-input"),
    btnOpenImage: document.getElementById("btn-open-image"),
    btnOpenVideo: document.getElementById("btn-open-video"),
    btnStartCamera: document.getElementById("btn-start-camera"),
    btnDetect: document.getElementById("btn-detect"),
    btnContinuous: document.getElementById("btn-continuous"),
    btnStopCamera: document.getElementById("btn-stop-camera"),
    btnSave: document.getElementById("btn-save"),
    imagePreview: document.getElementById("image-preview"),
    originalPreview: document.getElementById("original-preview"),
    cameraVideo: document.getElementById("camera-video"),
    videoFile: document.getElementById("video-file"),
    overlayCanvas: document.getElementById("overlay-canvas"),
    previewContainer: document.getElementById("preview-container"),
    previewLoading: document.getElementById("preview-loading"),
    placeholder: document.getElementById("placeholder"),
    previewSize: document.getElementById("preview-size"),
    previewMode: document.getElementById("preview-mode"),
    previewFps: document.getElementById("preview-fps"),
    previewSource: document.getElementById("preview-source"),
    compareEnabled: document.getElementById("compare-enabled"),
    compareSlider: document.getElementById("compare-slider"),
    compareControls: document.getElementById("compare-controls"),
    cameraDot: document.getElementById("camera-dot"),
    cameraStatus: document.getElementById("camera-status"),
    streamInfo: document.getElementById("stream-info"),
    countBadge: document.getElementById("count-badge"),
    detectionList: document.getElementById("detection-list"),
    detailsContent: document.getElementById("details-content"),
    statusMessage: document.getElementById("status-message"),
    modelName: document.getElementById("model-name"),
    modelType: document.getElementById("model-type"),
    modelMode: document.getElementById("model-mode"),
    modelBackend: document.getElementById("model-backend"),
    modelDnn: document.getElementById("model-dnn"),
    modelsList: document.getElementById("models-list"),
    detectionMode: document.getElementById("detection-mode"),
    modeDnnOption: document.getElementById("mode-dnn-option"),
    modeHint: document.getElementById("mode-hint"),
    thresholdRange: document.getElementById("threshold-range"),
    thresholdValue: document.getElementById("threshold-value"),
    thresholdHint: document.getElementById("threshold-hint"),
    badgeDot: document.getElementById("badge-dot"),
    badgeText: document.getElementById("badge-text"),
    processingIndicator: document.getElementById("processing-indicator"),
    btnExportPng: document.getElementById("btn-export-png"),
    btnExportJson: document.getElementById("btn-export-json"),
    btnExportCsv: document.getElementById("btn-export-csv"),
    btnSaveServer: document.getElementById("btn-save-server"),
    btnResetStats: document.getElementById("btn-reset-stats"),
    statAnalyses: document.getElementById("stat-analyses"),
    statDetections: document.getElementById("stat-detections"),
    statInference: document.getElementById("stat-inference"),
    statFps: document.getElementById("stat-fps"),
    statsChart: document.getElementById("stats-chart"),
    historyList: document.getElementById("history-list"),
};

// ---------------------------------------------------------------------
// Initialisation
// ---------------------------------------------------------------------
document.addEventListener("DOMContentLoaded", () => {
    initEventListeners();
    loadModelInfo();
    updateButtonStates();
    updateThresholdState();
    updateStatusUI();
    renderHistory();
    drawStatsChart();

    window.addEventListener("resize", () => {
        if (getActiveVideo() && AppState.lastResult) {
            drawOverlay(AppState.lastResult);
        } else {
            layoutOverlay();
            if (DOM.compareEnabled.checked) alignOriginalPreview();
        }
        drawStatsChart();
    });

    if (window.ResizeObserver) {
        new ResizeObserver(() => {
            if (getActiveVideo() && AppState.lastResult) {
                drawOverlay(AppState.lastResult);
            } else if (DOM.compareEnabled.checked) {
                alignOriginalPreview();
            }
        }).observe(DOM.previewContainer);
    }
});

function initEventListeners() {
    DOM.btnOpenImage.addEventListener("click", openImageDialog);
    DOM.btnOpenVideo.addEventListener("click", openVideoDialog);
    DOM.btnStartCamera.addEventListener("click", toggleCamera);
    DOM.btnDetect.addEventListener("click", () => detectCurrentSource(false));
    DOM.btnContinuous.addEventListener("click", toggleContinuous);
    DOM.btnStopCamera.addEventListener("click", stopActiveFlow);
    DOM.btnSave.addEventListener("click", downloadAnnotatedPng);
    DOM.fileInput.addEventListener("change", handleImageSelect);
    DOM.videoInput.addEventListener("change", handleVideoSelect);
    DOM.detectionMode.addEventListener("change", updateThresholdState);
    DOM.thresholdRange.addEventListener("input", () => {
        DOM.thresholdValue.textContent = `${Math.round(Number(DOM.thresholdRange.value) * 100)} %`;
    });
    DOM.compareEnabled.addEventListener("change", updateCompareView);
    DOM.compareSlider.addEventListener("input", applyCompareClip);
    DOM.btnExportPng.addEventListener("click", downloadAnnotatedPng);
    DOM.btnExportJson.addEventListener("click", exportJson);
    DOM.btnExportCsv.addEventListener("click", exportCsv);
    DOM.btnSaveServer.addEventListener("click", saveOnServer);
    DOM.btnResetStats.addEventListener("click", resetStatistics);
    DOM.cameraVideo.addEventListener("loadedmetadata", () => {
        DOM.previewSize.textContent = `${DOM.cameraVideo.videoWidth} x ${DOM.cameraVideo.videoHeight}`;
        DOM.previewSource.textContent = "Caméra locale";
        updateStatusUI();
    });
    DOM.videoFile.addEventListener("loadedmetadata", () => {
        DOM.previewSize.textContent = `${DOM.videoFile.videoWidth} x ${DOM.videoFile.videoHeight}`;
        updateStatusUI();
    });
    DOM.videoFile.addEventListener("error", () => {
        if (!AppState.videoRunning) return;
        showMessage(
            "Cette vidéo ne peut pas être lue par le navigateur (codec non pris en charge). " +
            "Essayez un MP4 H.264 ou un WebM VP8/VP9.",
            "error"
        );
    });
}

// ---------------------------------------------------------------------
// Ouverture d'une image locale
// ---------------------------------------------------------------------
function openImageDialog() {
    DOM.fileInput.value = "";
    DOM.fileInput.click();
}

function handleImageSelect(event) {
    const file = event.target.files[0];
    if (!file) return;

    if (!file.type.startsWith("image/")) {
        showMessage("Veuillez sélectionner un fichier image valide.", "error");
        return;
    }
    if (file.size > 10 * 1024 * 1024) {
        showMessage("L'image est trop grande (maximum 10 Mo).", "error");
        return;
    }

    stopActiveFlow({ silent: true });
    stopVideoFile({ silent: true, restoreImage: false });

    const reader = new FileReader();
    reader.onload = (e) => {
        AppState.sourceDataUrl = e.target.result;
        AppState.imageLoaded = true;
        AppState.imageName = file.name;
        AppState.sourceType = "image";

        AppState.annotatedDataUrl = null;
        AppState.lastDetections = [];
        AppState.lastResult = null;

        DOM.imagePreview.src = AppState.sourceDataUrl;
        DOM.imagePreview.style.display = "block";
        DOM.originalPreview.style.display = "none";
        DOM.cameraVideo.style.display = "none";
        DOM.videoFile.style.display = "none";
        DOM.placeholder.style.display = "none";
        DOM.previewMode.textContent = "--";
        DOM.previewFps.textContent = "-- FPS";
        DOM.previewSource.textContent = `Image : ${file.name}`;
        DOM.compareEnabled.checked = false;
        clearOverlay();

        const probe = new Image();
        probe.onload = () => {
            DOM.previewSize.textContent = `${probe.naturalWidth} x ${probe.naturalHeight}`;
        };
        probe.src = AppState.sourceDataUrl;

        resetResults();
        updateCompareView();
        updateButtonStates();
        updateStatusUI();
        showMessage("Image chargée. Lancez la détection.", "success");
    };
    reader.onerror = () => showMessage("Impossible de lire ce fichier image.", "error");
    reader.readAsDataURL(file);
}

// ---------------------------------------------------------------------
// Ouverture d'une vidéo locale
// ---------------------------------------------------------------------
function openVideoDialog() {
    DOM.videoInput.value = "";
    DOM.videoInput.click();
}

async function handleVideoSelect(event) {
    const file = event.target.files[0];
    if (!file) return;

    if (!file.type.startsWith("video/")) {
        showMessage("Veuillez sélectionner un fichier vidéo valide (MP4, WebM ou OGG).", "error");
        return;
    }
    if (file.size > 100 * 1024 * 1024) {
        showMessage("La vidéo est trop grande (maximum 100 Mo).", "error");
        return;
    }

    stopActiveFlow({ silent: true });
    stopVideoFile({ silent: true, restoreImage: false });

    AppState.videoObjectUrl = URL.createObjectURL(file);
    AppState.videoRunning = true;
    AppState.sourceType = "video";
    AppState.lastResult = null;
    AppState.lastDetections = [];
    AppState.annotatedDataUrl = null;

    DOM.videoFile.src = AppState.videoObjectUrl;
    DOM.videoFile.style.display = "block";
    DOM.imagePreview.style.display = "none";
    DOM.originalPreview.style.display = "none";
    DOM.cameraVideo.style.display = "none";
    DOM.placeholder.style.display = "none";
    DOM.previewMode.textContent = "--";
    DOM.previewSource.textContent = file.name;
    DOM.compareEnabled.checked = false;
    clearOverlay();
    resetResults();

    try {
        await DOM.videoFile.play();
    } catch (error) {
        console.warn("Lecture automatique bloquée :", error);
    }

    startFpsMeter(DOM.videoFile);
    updateCompareView();
    updateButtonStates();
    updateStatusUI();
    showMessage(
        "Vidéo chargée. Lancez une détection ou activez la détection continue.",
        "success"
    );
}

function stopVideoFile({ silent = false, restoreImage = true } = {}) {
    stopContinuous();
    if (AppState.videoRunning) {
        DOM.videoFile.pause();
    }
    if (AppState.videoObjectUrl) {
        URL.revokeObjectURL(AppState.videoObjectUrl);
        AppState.videoObjectUrl = null;
    }
    DOM.videoFile.removeAttribute("src");
    DOM.videoFile.load();
    DOM.videoFile.style.display = "none";
    AppState.videoRunning = false;
    if (AppState.sourceType === "video") {
        AppState.sourceType = AppState.imageLoaded ? "image" : null;
    }
    stopFpsMeter();
    clearOverlay();

    if (restoreImage && AppState.imageLoaded && AppState.sourceDataUrl) {
        showStaticImage();
    } else if (restoreImage) {
        DOM.placeholder.style.display = "";
        DOM.previewSize.textContent = "0 x 0";
        DOM.previewSource.textContent = "Aucune source";
    }

    updateCompareView();
    updateButtonStates();
    updateStatusUI();
    if (!silent) showMessage("Vidéo arrêtée.", "info");
}

function showStaticImage() {
    DOM.imagePreview.src = AppState.annotatedDataUrl || AppState.sourceDataUrl;
    DOM.imagePreview.style.display = "block";
    DOM.originalPreview.style.display = "none";
    DOM.cameraVideo.style.display = "none";
    DOM.videoFile.style.display = "none";
    DOM.placeholder.style.display = "none";
    DOM.previewFps.textContent = "-- FPS";
    DOM.previewSource.textContent = AppState.imageName
        ? `Image : ${AppState.imageName}`
        : "Image";

    const probe = new Image();
    probe.onload = () => {
        DOM.previewSize.textContent = `${probe.naturalWidth} x ${probe.naturalHeight}`;
    };
    probe.src = AppState.annotatedDataUrl || AppState.sourceDataUrl;

    clearOverlay();
    updateCompareView();
}

// ---------------------------------------------------------------------
// Caméra
// ---------------------------------------------------------------------
async function toggleCamera() {
    if (AppState.cameraRunning) {
        stopCamera();
        return;
    }

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        showMessage(
            "Ce navigateur ne permet pas l'accès à la caméra (contexte non sécurisé). " +
            "Utilisez http://127.0.0.1:8000 ou https.",
            "error"
        );
        return;
    }

    try {
        const stream = await navigator.mediaDevices.getUserMedia({
            video: { width: { ideal: 640 }, height: { ideal: 480 } },
            audio: false,
        });

        stopContinuous();
        stopVideoFile({ silent: true, restoreImage: false });

        AppState.cameraStream = stream;
        AppState.cameraRunning = true;
        AppState.sourceType = "camera";
        AppState.lastResult = null;
        AppState.lastDetections = [];
        AppState.annotatedDataUrl = null;

        DOM.cameraVideo.srcObject = stream;
        DOM.cameraVideo.style.display = "block";
        DOM.imagePreview.style.display = "none";
        DOM.originalPreview.style.display = "none";
        DOM.videoFile.style.display = "none";
        DOM.placeholder.style.display = "none";
        DOM.previewMode.textContent = "--";
        DOM.previewSource.textContent = "Caméra locale";
        DOM.compareEnabled.checked = false;
        clearOverlay();
        resetResults();

        startFpsMeter(DOM.cameraVideo);
        updateCompareView();
        updateButtonStates();
        updateStatusUI();
        showMessage(
            "Caméra activée. Cliquez sur « Détecter » ou activez la détection continue.",
            "success"
        );
    } catch (error) {
        console.error("Erreur caméra :", error);
        let message = "Impossible d'accéder à la caméra.";
        if (error.name === "NotAllowedError") {
            message = "Accès caméra refusé. Autorisez la caméra dans les réglages du navigateur.";
        } else if (error.name === "NotFoundError") {
            message = "Aucune caméra détectée sur cet ordinateur.";
        } else if (error.name === "NotReadableError") {
            message = "La caméra est déjà utilisée par une autre application.";
        }
        showMessage(message, "error");
        updateStatusUI();
    }
}

function stopCamera({ silent = false, restoreImage = true } = {}) {
    stopContinuous();
    stopFpsMeter();

    if (AppState.cameraStream) {
        AppState.cameraStream.getTracks().forEach((track) => track.stop());
        AppState.cameraStream = null;
    }
    AppState.cameraRunning = false;
    DOM.cameraVideo.srcObject = null;
    DOM.cameraVideo.style.display = "none";
    if (AppState.sourceType === "camera") {
        AppState.sourceType = AppState.imageLoaded ? "image" : null;
    }
    clearOverlay();

    if (restoreImage && AppState.imageLoaded && AppState.sourceDataUrl) {
        showStaticImage();
    } else if (restoreImage) {
        DOM.placeholder.style.display = "";
        DOM.previewSize.textContent = "0 x 0";
        DOM.previewSource.textContent = "Aucune source";
        DOM.previewFps.textContent = "-- FPS";
    }

    updateCompareView();
    updateButtonStates();
    updateStatusUI();
    if (!silent) showMessage("Caméra désactivée.", "info");
}

function stopActiveFlow(options = {}) {
    if (AppState.cameraRunning) {
        stopCamera(options);
    } else if (AppState.videoRunning) {
        stopVideoFile(options);
    }
}

function getActiveVideo() {
    if (AppState.cameraRunning) return DOM.cameraVideo;
    if (AppState.videoRunning) return DOM.videoFile;
    return null;
}

function updateStatusUI() {
    const video = getActiveVideo();
    const live = Boolean(video);
    DOM.cameraDot.classList.toggle("active", live);

    if (AppState.cameraRunning) {
        DOM.cameraStatus.textContent = "Caméra active";
        DOM.streamInfo.textContent = video.videoWidth
            ? `Source : caméra locale (${video.videoWidth} x ${video.videoHeight}).`
            : "Source : caméra locale, initialisation...";
    } else if (AppState.videoRunning) {
        DOM.cameraStatus.textContent = "Vidéo en cours";
        DOM.streamInfo.textContent = video.videoWidth
            ? `Vidéo : ${video.videoWidth} x ${video.videoHeight} — lecture en boucle.`
            : "Vidéo en cours de chargement...";
    } else {
        DOM.cameraStatus.textContent = "Flux désactivé";
        DOM.streamInfo.textContent = AppState.imageLoaded
            ? `Image statique : ${AppState.imageName || "chargée"}.`
            : "Aucune source active.";
    }
}

// ---------------------------------------------------------------------
// Seuil de confiance
// ---------------------------------------------------------------------
function thresholdApplicable() {
    const mode = DOM.detectionMode.value;
    const dnnAvailable = Boolean(AppState.modelInfo && AppState.modelInfo.dnn_available);
    return mode === "dnn" || (mode === "auto" && dnnAvailable);
}

function updateThresholdState() {
    const applicable = thresholdApplicable();
    DOM.thresholdRange.disabled = !applicable;
    DOM.thresholdHint.classList.toggle("active", applicable);
    DOM.thresholdHint.textContent = applicable
        ? "Appliqué aux probabilités du modèle Deep Learning (DNN)."
        : "Le seuil ne s'applique qu'aux probabilités du modèle Deep Learning.";
}

function currentThreshold() {
    return Number(DOM.thresholdRange.value);
}

// ---------------------------------------------------------------------
// Détection (image, vidéo ou caméra)
// ---------------------------------------------------------------------
async function detectCurrentSource(continuousTick) {
    if (AppState.busy) return;

    const video = getActiveVideo();
    if (!AppState.imageLoaded && !video) {
        showMessage("Aucune image ni flux vidéo/caméra disponible.", "error");
        return;
    }

    const sourceAtStart = AppState.sourceType;
    setBusy(true, continuousTick);
    const restoreLabel = DOM.btnDetect.innerHTML;
    if (!continuousTick) {
        DOM.btnDetect.innerHTML = '<span class="loading"></span> Analyse...';
    }

    try {
        let blob;
        let width = null;
        let height = null;

        if (video) {
            if (!video.videoWidth || !video.videoHeight) {
                throw new Error("Flux vidéo pas encore prêt, réessayez.");
            }
            width = video.videoWidth;
            height = video.videoHeight;
            blob = await captureVideoFrame(video);
        } else {
            blob = await (await fetch(AppState.sourceDataUrl)).blob();
        }

        const formData = new FormData();
        formData.append("file", blob, "frame.png");
        formData.append("mode", DOM.detectionMode.value);
        formData.append("confidence", String(currentThreshold()));

        const response = await fetch("/api/detect", { method: "POST", body: formData });
        let data;
        try {
            data = await response.json();
        } catch (parseError) {
            throw new Error("Réponse invalide du serveur.");
        }
        if (!response.ok) {
            throw new Error(data.detail || "Erreur lors de la détection.");
        }

        if (sourceAtStart !== AppState.sourceType) return;
        if (continuousTick && !AppState.continuous) return;

        applyDetectionResult(data, { live: Boolean(video) });

        if (!continuousTick) {
            showMessage(
                `Détection terminée : ${data.count} objet(s) en ${data.elapsed_ms} ms` +
                ` — seuil ${Math.round((data.threshold || 0) * 100)} %` +
                `${data.threshold_applied ? "" : " (non appliqué à ce mode)"}.`,
                "success"
            );
        }
    } catch (error) {
        console.error("Erreur détection :", error);
        if (!continuousTick) {
            showMessage(error.message || "Erreur lors de la détection.", "error");
        } else {
            stopContinuous();
            showMessage(error.message || "Détection continue interrompue.", "error");
        }
    } finally {
        setBusy(false, continuousTick);
        if (!continuousTick) {
            DOM.btnDetect.innerHTML = restoreLabel;
        }
    }
}

function applyDetectionResult(data, { live }) {
    AppState.lastDetections = data.detections || [];
    AppState.lastResult = data;

    if (live) {
        drawOverlay(data);
        DOM.previewMode.textContent = data.mode_label || data.mode;
        DOM.previewSize.textContent = `${data.width} x ${data.height}`;
        AppState.annotatedDataUrl = data.image;
        DOM.originalPreview.style.display = "none";
        DOM.compareEnabled.checked = false;
        updateCompareView();
    } else {
        AppState.annotatedDataUrl = data.image;
        DOM.imagePreview.src = data.image;
        DOM.imagePreview.style.display = "block";
        DOM.originalPreview.style.display = "none";
        DOM.cameraVideo.style.display = "none";
        DOM.videoFile.style.display = "none";
        DOM.placeholder.style.display = "none";
        DOM.previewMode.textContent = data.mode_label || data.mode;
        DOM.previewSize.textContent = `${data.width} x ${data.height}`;
        clearOverlay();
        if (AppState.sourceType === "image") {
            AppState.imageLoaded = true;
        }
        updateCompareView();
    }

    displayDetectionResults(data);
    recordAnalysis(data);
    updateButtonStates();
}

function captureVideoFrame(video) {
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
    return new Promise((resolve, reject) => {
        canvas.toBlob(
            (blob) => (blob ? resolve(blob) : reject(new Error("Capture impossible."))),
            "image/png"
        );
    });
}

// ---------------------------------------------------------------------
// Détection continue (caméra ou vidéo)
// ---------------------------------------------------------------------
function toggleContinuous() {
    if (AppState.continuous) {
        stopContinuous();
        showMessage("Détection continue désactivée.", "info");
    } else if (getActiveVideo()) {
        AppState.continuous = true;
        updateButtonStates();
        showMessage("Détection continue activée (environ 2 analyses par seconde).", "info");
        continuousLoop();
    }
}

function continuousLoop() {
    if (!AppState.continuous || !getActiveVideo()) return;
    detectCurrentSource(true).then(() => {
        if (AppState.continuous && getActiveVideo()) {
            AppState.continuousTimer = setTimeout(continuousLoop, 400);
        }
    });
}

function stopContinuous() {
    AppState.continuous = false;
    if (AppState.continuousTimer) {
        clearTimeout(AppState.continuousTimer);
        AppState.continuousTimer = null;
    }
    updateButtonStates();
}

// ---------------------------------------------------------------------
// Affichage des résultats
// ---------------------------------------------------------------------
function displayDetectionResults(data) {
    DOM.countBadge.textContent = data.count;
    DOM.countBadge.classList.toggle("zero", data.count === 0);

    if (data.detections && data.detections.length > 0) {
        DOM.detectionList.innerHTML = data.detections
            .map((det) => {
                const hasProbability =
                    det.score !== null && det.score !== undefined && det.score_kind === "probability";
                const percent = hasProbability
                    ? Math.min(100, Math.max(0, det.score * 100))
                    : 0;
                const bar = hasProbability
                    ? `<div class="confidence-bar">
                           <div class="confidence-fill" style="width: ${percent}%"></div>
                       </div>`
                    : "";
                return `
                    <div class="detection-item">
                        <div class="detection-icon">${getDetectionIcon(det.label)}</div>
                        <div class="detection-info">
                            <div class="detection-label">${escapeHtml(det.label)}</div>
                            <div class="detection-score ${scoreClass(det)}">
                                ${escapeHtml(det.score_text)}
                                <span class="score-tag">${scoreTag(det)}</span>
                            </div>
                            ${bar}
                        </div>
                    </div>`;
            })
            .join("");
    } else {
        DOM.detectionList.innerHTML = `
            <div class="empty-state">
                <p>Aucun objet détecté pour ce réglage.</p>
                <p class="placeholder-hint">
                    Essayez une image plus lumineuse, un autre mode ou un seuil plus bas.
                </p>
            </div>`;
    }

    const thresholdText = data.threshold_applied
        ? `${Math.round(data.threshold * 100)} % (appliqué au DNN)`
        : `${Math.round(data.threshold * 100)} % (non appliqué à ce mode)`;

    const lines = [];
    lines.push(`<div class="detail-line"><strong>Mode utilisé :</strong> ${escapeHtml(data.mode_label || data.mode)}</div>`);
    lines.push(`<div class="detail-line"><strong>Modèle :</strong> ${escapeHtml(data.model_name || "--")}</div>`);
    lines.push(`<div class="detail-line"><strong>Nombre de détections :</strong> ${data.count}</div>`);
    lines.push(`<div class="detail-line"><strong>Temps d'analyse :</strong> ${data.elapsed_ms} ms</div>`);
    lines.push(`<div class="detail-line"><strong>Résolution analysée :</strong> ${data.width} x ${data.height}</div>`);
    lines.push(`<div class="detail-line"><strong>Seuil de confiance :</strong> ${escapeHtml(thresholdText)}</div>`);
    if (data.messages && data.messages.length > 0) {
        lines.push('<div class="detail-line"><strong>Objets :</strong></div>');
        data.messages.forEach((msg) => lines.push(`<div class="detail-line">• ${escapeHtml(msg)}</div>`));
    }
    lines.push(`<div class="detail-line muted">${escapeHtml(data.score_policy || "")}</div>`);
    DOM.detailsContent.innerHTML = lines.join("");
}

function resetResults() {
    DOM.countBadge.textContent = "0";
    DOM.countBadge.classList.add("zero");
    DOM.detectionList.innerHTML = `
        <div class="empty-state">
            <p>Aucune détection pour le moment</p>
        </div>`;
    DOM.detailsContent.innerHTML =
        '<p class="muted">Les détails apparaîtront ici après détection.</p>';
}

function scoreClass(det) {
    if (det.score_kind === "probability") return "score-probability";
    if (det.score_kind === "svm_score") return "score-svm";
    return "score-unknown";
}

function scoreTag(det) {
    if (det.score_kind === "probability") return "prob.";
    if (det.score_kind === "svm_score") return "SVM";
    return "n/d";
}

function getDetectionIcon(label) {
    const value = (label || "").toLowerCase();
    const icons = {
        visage: "👤", personne: "🧍", œil: "👁️", oeil: "👁️",
        voiture: "🚗", "vélo": "🚲", moto: "🏍️", bus: "🚌", train: "🚆",
        camion: "🚚", bateau: "🚤", avion: "✈️", oiseau: "🐦", chat: "🐱",
        chien: "🐶", cheval: "🐴", mouton: "🐑", vache: "🐄",
        chaise: "🪑", canapé: "🛋️", table: "🪵", bouteille: "🍾",
        tasse: "☕", livre: "📘", horloge: "🕒", téléphone: "📱",
        "ordinateur portable": "💻", clavier: "⌨️", souris: "🖱️",
        téléviseur: "📺", banane: "🍌", pomme: "🍎", pizza: "🍕",
        gâteau: "🍰", plante: "🪴", sac: "🎒", valise: "🧳",
    };
    for (const [key, icon] of Object.entries(icons)) {
        if (value.includes(key)) return icon;
    }
    return "📦";
}

// ---------------------------------------------------------------------
// Overlay des boîtes sur le flux vidéo/caméra
// ---------------------------------------------------------------------
function layoutOverlay() {
    const video = getActiveVideo();
    const canvas = DOM.overlayCanvas;

    if (!video) {
        canvas.style.width = "0px";
        canvas.style.height = "0px";
        return null;
    }

    const rect = video.getBoundingClientRect();
    const containerRect = DOM.previewContainer.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0) {
        canvas.style.width = "0px";
        canvas.style.height = "0px";
        return null;
    }

    canvas.width = Math.round(rect.width);
    canvas.height = Math.round(rect.height);
    canvas.style.width = `${rect.width}px`;
    canvas.style.height = `${rect.height}px`;
    canvas.style.left = `${rect.left - containerRect.left}px`;
    canvas.style.top = `${rect.top - containerRect.top}px`;
    return canvas;
}

function drawOverlay(data) {
    const canvas = layoutOverlay();
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (!data || !data.detections || canvas.width === 0) return;

    const scaleX = canvas.width / data.width;
    const scaleY = canvas.height / data.height;

    ctx.lineWidth = 2;
    ctx.font = "13px Inter, Segoe UI, sans-serif";
    ctx.textBaseline = "top";

    data.detections.forEach((det) => {
        const [x, y, w, h] = det.box;
        const color = rgbToCss(det.color);
        const label = `${det.label} - ${det.score_text}`;

        ctx.strokeStyle = color;
        ctx.strokeRect(x * scaleX, y * scaleY, w * scaleX, h * scaleY);

        const textWidth = ctx.measureText(label).width;
        const textHeight = 18;
        const labelY = Math.max(0, y * scaleY - textHeight);
        ctx.fillStyle = color;
        ctx.fillRect(x * scaleX, labelY, textWidth + 10, textHeight);
        ctx.fillStyle = "#ffffff";
        ctx.fillText(label, x * scaleX + 5, labelY + 2);
    });
}

function clearOverlay() {
    if (!DOM.overlayCanvas) return;
    const ctx = DOM.overlayCanvas.getContext("2d");
    ctx.clearRect(0, 0, DOM.overlayCanvas.width, DOM.overlayCanvas.height);
    DOM.overlayCanvas.style.width = "0px";
    DOM.overlayCanvas.style.height = "0px";
}

function rgbToCss(rgb) {
    if (!Array.isArray(rgb) || rgb.length < 3) return "#3b82f6";
    return `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`;
}

// ---------------------------------------------------------------------
// Comparaison original / annoté
// ---------------------------------------------------------------------
function updateCompareView() {
    const canCompare =
        AppState.sourceType === "image" &&
        Boolean(AppState.annotatedDataUrl) &&
        Boolean(AppState.sourceDataUrl);

    DOM.compareEnabled.disabled = !canCompare;
    if (!canCompare) {
        DOM.compareEnabled.checked = false;
    }

    const enabled = canCompare && DOM.compareEnabled.checked;
    DOM.compareControls.hidden = !enabled;
    DOM.originalPreview.style.display = enabled ? "block" : "none";
    DOM.compareSlider.disabled = !enabled;

    if (enabled) {
        DOM.originalPreview.src = AppState.sourceDataUrl;
        alignOriginalPreview();
        applyCompareClip();
    }
}

function alignOriginalPreview() {
    // L'image annotée est centrée par le flex et garde son ratio. On aligne
    // l'original sur exactement la même boîte pour que le clip au curseur
    // corresponde aux pixels de l'image, et non aux marges du conteneur.
    const containerRect = DOM.previewContainer.getBoundingClientRect();
    const annotatedRect = DOM.imagePreview.getBoundingClientRect();
    if (!annotatedRect.width || !annotatedRect.height) return;
    DOM.originalPreview.style.inset = "auto";
    DOM.originalPreview.style.left = `${annotatedRect.left - containerRect.left}px`;
    DOM.originalPreview.style.top = `${annotatedRect.top - containerRect.top}px`;
    DOM.originalPreview.style.width = `${annotatedRect.width}px`;
    DOM.originalPreview.style.height = `${annotatedRect.height}px`;
}

function applyCompareClip() {
    alignOriginalPreview();
    const value = Math.min(100, Math.max(0, Number(DOM.compareSlider.value)));
    DOM.originalPreview.style.clipPath = `inset(0 ${100 - value}% 0 0)`;
}

// ---------------------------------------------------------------------
// FPS du flux (requestVideoFrameCallback)
// ---------------------------------------------------------------------
function startFpsMeter(video) {
    stopFpsMeter();
    if (!video || typeof video.requestVideoFrameCallback !== "function") {
        DOM.previewFps.textContent = "n/d";
        return;
    }

    AppState.fpsFrames = 0;
    AppState.fpsStart = performance.now();

    const onFrame = () => {
        if (getActiveVideo() !== video) return;
        AppState.fpsFrames += 1;
        const now = performance.now();
        const elapsed = now - AppState.fpsStart;
        if (elapsed >= 1000) {
            AppState.fps = Math.round((AppState.fpsFrames * 1000) / elapsed);
            AppState.fpsFrames = 0;
            AppState.fpsStart = now;
            updateFpsUI();
        }
        AppState.fpsRaf = video.requestVideoFrameCallback(onFrame);
    };
    AppState.fpsRaf = video.requestVideoFrameCallback(onFrame);
}

function stopFpsMeter() {
    const video = getActiveVideo();
    if (video && AppState.fpsRaf !== null && typeof video.cancelVideoFrameCallback === "function") {
        video.cancelVideoFrameCallback(AppState.fpsRaf);
    }
    AppState.fpsRaf = null;
    AppState.fps = 0;
    DOM.previewFps.textContent = "-- FPS";
    updateFpsUI();
}

function updateFpsUI() {
    DOM.previewFps.textContent = AppState.fps > 0 ? `${AppState.fps} FPS` : "n/d";
    DOM.statFps.textContent = AppState.fps > 0 ? `${AppState.fps}` : "--";
}

// ---------------------------------------------------------------------
// Statistiques et historique
// ---------------------------------------------------------------------
function recordAnalysis(data) {
    const now = new Date();
    AppState.totalAnalyses += 1;
    AppState.totalDetections += data.count;
    AppState.totalElapsed += data.elapsed_ms || 0;

    AppState.history.unshift({
        time: now.toLocaleTimeString("fr-FR"),
        modeLabel: data.mode_label || data.mode,
        model: data.model_name || "",
        count: data.count,
        elapsed: data.elapsed_ms || 0,
        width: data.width,
        height: data.height,
        threshold: data.threshold,
        thresholdApplied: data.threshold_applied,
        detections: data.detections || [],
    });
    if (AppState.history.length > 30) {
        AppState.history.length = 30;
    }

    DOM.statAnalyses.textContent = String(AppState.totalAnalyses);
    DOM.statDetections.textContent = String(AppState.totalDetections);
    const average = AppState.totalAnalyses > 0
        ? AppState.totalElapsed / AppState.totalAnalyses
        : 0;
    DOM.statInference.textContent = `${average.toFixed(1)} ms`;

    renderHistory();
    drawStatsChart();
}

function renderHistory() {
    if (AppState.history.length === 0) {
        DOM.historyList.innerHTML = '<p class="muted">Aucune analyse enregistrée.</p>';
        return;
    }

    DOM.historyList.innerHTML = AppState.history
        .slice(0, 8)
        .map((entry) => {
            const mode = entry.modeLabel.includes("Deep Learning") ? "DNN" : "Classique";
            return `
                <div class="history-item">
                    <span class="history-time">${escapeHtml(entry.time)}</span>
                    <span class="history-mode" title="${escapeHtml(entry.model)}">${mode}</span>
                    <span class="history-count">${entry.count}</span>
                    <span class="history-elapsed">${entry.elapsed.toFixed(1)} ms</span>
                </div>`;
        })
        .join("");
}

function drawStatsChart() {
    const canvas = DOM.statsChart;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const width = rect.width || canvas.parentElement.clientWidth || 300;
    const height = 140;
    const dpr = window.devicePixelRatio || 1;

    canvas.width = Math.max(1, Math.round(width * dpr));
    canvas.height = Math.round(height * dpr);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const counts = AppState.history.slice(0, 12).map((entry) => entry.count).reverse();
    const styles = getComputedStyle(document.documentElement);
    const borderColor = styles.getPropertyValue("--border-color").trim() || "#3a5273";
    const accent = styles.getPropertyValue("--accent-blue").trim() || "#3b82f6";
    const green = styles.getPropertyValue("--accent-green").trim() || "#22c55e";
    const muted = styles.getPropertyValue("--fg-muted").trim() || "#6b7c93";

    ctx.strokeStyle = borderColor;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, height - 18);
    ctx.lineTo(width, height - 18);
    ctx.stroke();

    if (counts.length === 0) {
        ctx.fillStyle = muted;
        ctx.font = "12px Inter, Segoe UI, sans-serif";
        ctx.textAlign = "center";
        ctx.fillText("Aucune analyse", width / 2, height / 2);
        return;
    }

    const maxCount = Math.max(1, ...counts);
    const gap = 8;
    const barWidth = Math.max(6, (width - gap * (counts.length + 1)) / counts.length);

    counts.forEach((count, index) => {
        const barHeight = (count / maxCount) * (height - 46);
        const x = gap + index * (barWidth + gap);
        const y = height - 18 - barHeight;

        const gradient = ctx.createLinearGradient(0, y, 0, height - 18);
        gradient.addColorStop(0, green);
        gradient.addColorStop(1, accent);
        ctx.fillStyle = gradient;
        ctx.fillRect(x, y, barWidth, barHeight);

        ctx.fillStyle = muted;
        ctx.font = "10px Inter, Segoe UI, sans-serif";
        ctx.textAlign = "center";
        ctx.fillText(String(count), x + barWidth / 2, y - 4);
    });
}

function resetStatistics() {
    AppState.history = [];
    AppState.totalAnalyses = 0;
    AppState.totalDetections = 0;
    AppState.totalElapsed = 0;
    DOM.statAnalyses.textContent = "0";
    DOM.statDetections.textContent = "0";
    DOM.statInference.textContent = "-- ms";
    renderHistory();
    drawStatsChart();
    showMessage("Statistiques et historique réinitialisés.", "info");
}

// ---------------------------------------------------------------------
// Exports (client) et sauvegarde serveur
// ---------------------------------------------------------------------
function timestamp() {
    const now = new Date();
    const pad = (value) => String(value).padStart(2, "0");
    return `${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}_` +
        `${pad(now.getHours())}${pad(now.getMinutes())}${pad(now.getSeconds())}`;
}

function downloadBlob(blob, filename) {
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function downloadAnnotatedPng() {
    if (!AppState.annotatedDataUrl) {
        showMessage("Lancez d'abord une détection pour exporter une image annotée.", "error");
        return;
    }
    try {
        const blob = await (await fetch(AppState.annotatedDataUrl)).blob();
        downloadBlob(blob, `robotvision_${timestamp()}.png`);
        showMessage("Image annotée téléchargée.", "success");
    } catch (error) {
        console.error("Erreur export PNG :", error);
        showMessage("Impossible de télécharger l'image annotée.", "error");
    }
}

function exportJson() {
    if (!AppState.lastResult) {
        showMessage("Aucune détection à exporter.", "error");
        return;
    }
    const result = AppState.lastResult;
    const payload = {
        application: "RobotVision AI",
        version: "3.0.0",
        exported_at: new Date().toISOString(),
        mode: result.mode,
        mode_label: result.mode_label,
        model_name: result.model_name,
        threshold: result.threshold,
        threshold_applied: result.threshold_applied,
        score_policy: result.score_policy,
        elapsed_ms: result.elapsed_ms,
        width: result.width,
        height: result.height,
        count: result.count,
        detections: (result.detections || []).map((det) => ({
            id: det.id,
            label: det.label,
            score: det.score,
            score_kind: det.score_kind,
            score_text: det.score_text,
            box: det.box,
        })),
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], {
        type: "application/json;charset=utf-8",
    });
    downloadBlob(blob, `robotvision_${timestamp()}.json`);
    showMessage("Résultats exportés en JSON.", "success");
}

function exportCsv() {
    if (!AppState.lastResult) {
        showMessage("Aucune détection à exporter.", "error");
        return;
    }
    const rows = [["id", "classe", "score", "type_score", "x", "y", "largeur", "hauteur"]];
    (AppState.lastResult.detections || []).forEach((det) => {
        const [x, y, w, h] = det.box;
        rows.push([
            det.id,
            det.label,
            det.score === null || det.score === undefined ? "" : det.score,
            det.score_kind || "non_disponible",
            x, y, w, h,
        ]);
    });
    const csv = rows
        .map((row) => row.map(csvCell).join(","))
        .join("\r\n");
    const blob = new Blob(["\uFEFF" + csv], { type: "text/csv;charset=utf-8" });
    downloadBlob(blob, `robotvision_${timestamp()}.csv`);
    showMessage("Résultats exportés en CSV.", "success");
}

function csvCell(value) {
    const text = String(value ?? "");
    if (/[",\r\n]/.test(text)) {
        return `"${text.replace(/"/g, '""')}"`;
    }
    return text;
}

async function saveOnServer() {
    if (!AppState.annotatedDataUrl) {
        showMessage("Lancez d'abord une détection.", "error");
        return;
    }
    try {
        const blob = await (await fetch(AppState.annotatedDataUrl)).blob();
        const formData = new FormData();
        formData.append("file", blob, "resultat.png");

        const response = await fetch("/api/save", { method: "POST", body: formData });
        const data = await response.json();
        if (!response.ok) {
            throw new Error(data.detail || "Erreur lors de l'enregistrement.");
        }

        DOM.detailsContent.insertAdjacentHTML(
            "beforeend",
            `<div class="detail-line"><strong>Image enregistrée :</strong>
             <a href="${data.url}" target="_blank" rel="noopener">${escapeHtml(data.filename)}</a></div>`
        );
        showMessage(`Image enregistrée sur le serveur : ${data.filename}`, "success");
    } catch (error) {
        console.error("Erreur sauvegarde serveur :", error);
        showMessage(error.message || "Erreur lors de l'enregistrement.", "error");
    }
}

// ---------------------------------------------------------------------
// Informations sur les modèles
// ---------------------------------------------------------------------
async function loadModelInfo() {
    try {
        const response = await fetch("/api/model-info");
        if (!response.ok) throw new Error("Réponse serveur invalide.");
        const data = await response.json();
        AppState.modelInfo = data;

        DOM.modelName.textContent = data.mode_label;
        DOM.modelMode.textContent = data.dnn_available
            ? "SSD MobileNet V2 / COCO"
            : "Haar Cascades + HOG/SVM";
        DOM.modelType.textContent = data.architecture;
        DOM.modelBackend.textContent = data.backend;
        DOM.modelDnn.textContent = data.dnn_available
            ? "SSD MobileNet V2 installé"
            : "Non installé (mode classique)";
        DOM.modelDnn.classList.toggle("unavailable", !data.dnn_available);

        DOM.modeDnnOption.disabled = !data.dnn_available;
        DOM.modeHint.textContent = data.dnn_available
            ? "Modèle SSD disponible : le mode auto l'utilise et le seuil s'applique."
            : "SSD absent : le mode auto utilise Haar + HOG. Voir le README pour l'installer.";
        DOM.previewMode.textContent = data.mode_label;
        DOM.badgeText.textContent = data.dnn_available
            ? "Modèle Deep Learning disponible"
            : "Mode classique OpenCV";
        DOM.badgeDot.classList.toggle("classical", !data.dnn_available);
        DOM.badgeDot.classList.remove("offline");

        renderModelsList(data.models || []);
        updateThresholdState();
    } catch (error) {
        console.error("Erreur chargement infos modèle :", error);
        DOM.modelName.textContent = "Serveur indisponible";
        DOM.modeHint.textContent = "Impossible de joindre /api/model-info.";
        DOM.badgeText.textContent = "Moteur indisponible";
        DOM.badgeDot.classList.add("offline");
        DOM.modelsList.innerHTML = '<p class="muted">Liste indisponible.</p>';
        showMessage("Impossible de charger les informations du modèle.", "error");
        updateThresholdState();
    }
}

function renderModelsList(models) {
    if (!models.length) {
        DOM.modelsList.innerHTML = '<p class="muted">Aucun modèle signalé.</p>';
        return;
    }
    DOM.modelsList.innerHTML = models
        .map((model) => {
            const classes = model.classes > 0 ? `${model.classes} classe(s)` : "0 classe";
            const status = model.loaded ? "chargé" : "absent";
            return `
                <div class="model-item ${model.loaded ? "" : "absent"}">
                    <span class="model-dot"></span>
                    <div>
                        <span class="model-name">${escapeHtml(model.name)}</span>
                        <span class="model-note">
                            ${escapeHtml(model.family)} · ${status} · ${classes}<br>
                            ${escapeHtml(model.file)} — ${escapeHtml(model.note)}
                        </span>
                    </div>
                </div>`;
        })
        .join("");
}

// ---------------------------------------------------------------------
// Utilitaires d'interface
// ---------------------------------------------------------------------
function updateButtonStates() {
    const video = getActiveVideo();
    const hasSource = AppState.imageLoaded || Boolean(video);

    DOM.btnDetect.disabled = !hasSource || AppState.busy;
    DOM.btnStopCamera.disabled = !video;
    DOM.btnSave.disabled = !AppState.annotatedDataUrl || AppState.busy;
    DOM.btnStartCamera.disabled = AppState.cameraRunning;
    DOM.btnOpenImage.disabled = AppState.busy;
    DOM.btnOpenVideo.disabled = AppState.busy;
    DOM.btnContinuous.disabled = !video;
    DOM.btnContinuous.classList.toggle("active-toggle", AppState.continuous);
    DOM.btnContinuous.innerHTML = AppState.continuous
        ? '<span class="btn-icon">⚡</span> Détection continue : ON'
        : '<span class="btn-icon">⚡</span> Détection continue : OFF';

    DOM.btnExportPng.disabled = !AppState.annotatedDataUrl;
    DOM.btnExportJson.disabled = !AppState.lastResult;
    DOM.btnExportCsv.disabled = !AppState.lastResult;
    DOM.btnSaveServer.disabled = !AppState.annotatedDataUrl || AppState.busy;
}

function setBusy(busy, quiet = false) {
    AppState.busy = busy;
    DOM.processingIndicator.hidden = !busy;
    DOM.previewLoading.hidden = !busy || quiet;
    updateButtonStates();
}

function showMessage(text, type = "info") {
    DOM.statusMessage.textContent = text;
    DOM.statusMessage.className = `message ${type}`;
    DOM.statusMessage.style.display = "block";
    clearTimeout(showMessage.timer);
    showMessage.timer = setTimeout(() => {
        DOM.statusMessage.style.display = "none";
    }, 6000);
}

function escapeHtml(value) {
    return String(value)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
}

// Libère les ressources à la fermeture de la page
window.addEventListener("beforeunload", () => {
    if (AppState.cameraStream) {
        AppState.cameraStream.getTracks().forEach((track) => track.stop());
    }
    if (AppState.videoObjectUrl) {
        URL.revokeObjectURL(AppState.videoObjectUrl);
    }
});
