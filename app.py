"""
app.py - Application web RobotVision AI (FastAPI).
====================================================

Point d'entrée principal du projet :

    uvicorn app:app --reload

Architecture :
- routes HTTP et validation dans ce fichier ;
- traitement d'image et modèles dans ``detector.py`` ;
- capture webcam de bureau dans ``camera.py`` (interface Tkinter).

Les inférences CPU sont exécutées dans un thread de travail
(``run_in_threadpool``) pour ne jamais bloquer la boucle asynchrone.
"""

import base64
import io
import logging
import os
import sys
import threading
import warnings
from pathlib import Path

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from PIL import Image, ImageOps
from starlette.concurrency import run_in_threadpool
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request

# Permettre l'import des modules locaux quel que soit le dossier courant
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from detector import ObjectDetector  # noqa: E402

# ----------------------------------------------------------------------
# Configuration des chemins
# ----------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
STATIC_DIR = BASE_DIR / "static"
TEMPLATES_DIR = BASE_DIR / "templates"

for folder in (
    RESULTS_DIR,
    STATIC_DIR,
    STATIC_DIR / "css",
    STATIC_DIR / "js",
    TEMPLATES_DIR,
):
    folder.mkdir(parents=True, exist_ok=True)

MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 Mo
MAX_IMAGE_PIXELS = 40_000_000  # protection contre les images « bombes »
MODES_AUTORISES = {"auto", "classique", "dnn"}
FORMATS_IMAGES = {"image/jpeg", "image/png", "image/webp", "image/bmp"}

logger = logging.getLogger(__name__)
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

# ----------------------------------------------------------------------
# Application
# ----------------------------------------------------------------------
app = FastAPI(
    title="RobotVision AI",
    description=(
        "Détection d'objets pédagogique : Haar Cascades, HOG/SVM et "
        "SSD MobileNet V2 optionnel exécuté par OpenCV."
    ),
    version="3.0.0",
)

# Pas de credentials : l'application est locale et n'utilise pas de cookies.
# On limite les origines cross-origin à localhost/127.0.0.1 : la page servie
# par le même serveur n'a pas besoin de CORS, et un site distant ne peut pas
# lire les réponses de l'API locale.
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/results", StaticFiles(directory=str(RESULTS_DIR)), name="results")

templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

# Détecteur partagé (chargé une seule fois au démarrage)
detector = ObjectDetector(models_dir=MODELS_DIR)

# OpenCV DNN n'est pas garanti thread-safe : on sérialise les inférences.
# Cela protège aussi la lecture de ``detector.last_mode``.
_inference_lock = threading.Lock()


# ----------------------------------------------------------------------
# Utilitaires de validation
# ----------------------------------------------------------------------
async def lire_upload(file: UploadFile) -> bytes:
    """Lit l'upload en mémoire avec une limite stricte de taille.

    On ne lit jamais tout le fichier avant de vérifier sa taille : cela évite
    qu'un fichier gigantesque épuise la mémoire du serveur.
    """
    contents = await file.read(MAX_IMAGE_BYTES + 1)
    if len(contents) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image trop grande (max 10 Mo).")
    return contents


def corriger_orientation_exif(image, contents: bytes):
    """Applique l'orientation EXIF, comme le fait déjà le navigateur.

    Sans cette correction, une photo de téléphone peut être affichée à
    l'horizontale dans l'aperçu mais analysée/annotée à la verticale.
    """
    try:
        with Image.open(io.BytesIO(contents)) as pil_image:
            orientation = pil_image.getexif().get(274, 1)
            if orientation not in (None, 1):
                corrigee = ImageOps.exif_transpose(pil_image).convert("RGB")
                image = cv2.cvtColor(np.asarray(corrigee), cv2.COLOR_RGB2BGR)
    except Exception as exc:  # EXIF absent, illisible ou format sans EXIF
        logger.debug("Orientation EXIF non appliquée : %s", exc)
    return image


def decoder_image(contents: bytes):
    """Décode un flux binaire en image OpenCV, ou lève une erreur HTTP."""
    if not contents:
        raise HTTPException(status_code=400, detail="Fichier vide.")
    if len(contents) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image trop grande (max 10 Mo).")

    # Pré-vérification des dimensions à partir de l'en-tête uniquement.
    # Pillow ne décompresse pas les pixels ici, ce qui évite d'allouer des
    # centaines de Mo pour une image « bombe » avant de la rejeter.
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(contents)) as probe:
                probe_width, probe_height = probe.size
        if probe_width * probe_height > MAX_IMAGE_PIXELS:
            raise HTTPException(
                status_code=413,
                detail=(
                    f"Image trop grande ({probe_width}×{probe_height}). "
                    f"Maximum : {MAX_IMAGE_PIXELS // 1_000_000} mégapixels."
                ),
            )
    except HTTPException:
        raise
    except Image.DecompressionBombError:
        raise HTTPException(
            status_code=413,
            detail=(
                "Image trop grande : dimensions dangereuses. "
                f"Maximum : {MAX_IMAGE_PIXELS // 1_000_000} mégapixels."
            ),
        )
    except Exception as exc:
        # Format non reconnu par Pillow : cv2.imdecode fera le diagnostic.
        logger.debug("Pré-vérification des dimensions impossible : %s", exc)

    image = cv2.imdecode(np.frombuffer(contents, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(
            status_code=400,
            detail=(
                "Impossible de décoder l'image. Formats acceptés : "
                "JPG, JPEG, PNG, WebP, BMP."
            ),
        )

    # Vérifier le nombre de pixels AVANT d'ouvrir l'image avec Pillow pour
    # l'EXIF : cela bloque les images compressées « décompression bomb ».
    height, width = image.shape[:2]
    if width * height > MAX_IMAGE_PIXELS:
        raise HTTPException(
            status_code=413,
            detail=(
                f"Image trop grande une fois décodée ({width}×{height}). "
                f"Maximum : {MAX_IMAGE_PIXELS // 1_000_000} mégapixels."
            ),
        )

    # L'orientation EXIF ne change pas le nombre de pixels.
    return corriger_orientation_exif(image, contents)


def verifier_type_image(file: UploadFile) -> None:
    """Vérifie le type MIME déclaré sans faire confiance au nom de fichier."""
    content_type = (file.content_type or "").split(";")[0].strip().lower()
    if content_type not in FORMATS_IMAGES:
        raise HTTPException(
            status_code=400,
            detail=(
                "Format non pris en charge. Utilisez une image "
                "JPG, JPEG, PNG, WebP ou BMP."
            ),
        )


def executer_detection(image, mode: str, confidence: float):
    """Exécute une inférence protégée par un verrou.

    Retourne aussi le mode réellement utilisé, capturé sous le même verrou
    afin d'éviter qu'une requête concurrente ne modifie ``last_mode``.
    """
    with _inference_lock:
        annotated, detections, elapsed_ms = detector.detect(
            image, mode, confidence
        )
        return annotated, detections, elapsed_ms, detector.last_mode


def normaliser_mode(mode: str) -> str:
    """Vérifie le mode de détection demandé par le client."""
    value = (mode or "auto").strip().lower()
    if value not in MODES_AUTORISES:
        raise HTTPException(
            status_code=400,
            detail=f"Mode inconnu '{mode}'. Valeurs acceptées : auto, classique, dnn.",
        )
    return value


# ----------------------------------------------------------------------
# Routes
# ----------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    """Page principale de l'application."""
    return templates.TemplateResponse(request=request, name="index.html", context={})


@app.post("/api/detect")
async def detect_objects(
    file: UploadFile = File(...),
    mode: str = Form("auto"),
    confidence: float = Form(0.5),
):
    """Détecte les objets d'une image et retourne l'image annotée.

    - ``mode`` : ``auto`` (DNN si installé), ``classique`` ou ``dnn`` ;
    - ``confidence`` : seuil 0 à 1, appliqué uniquement au modèle DNN.
      Haar et HOG/SVM ne produisent pas de probabilité calibrée.
    """
    requested_mode = normaliser_mode(mode)
    verifier_type_image(file)

    if not 0.0 <= confidence <= 1.0:
        raise HTTPException(
            status_code=400,
            detail="Le seuil de confiance doit être compris entre 0 et 1.",
        )

    contents = await lire_upload(file)
    image = decoder_image(contents)

    try:
        annotated, detections, elapsed_ms, mode_utilise = await run_in_threadpool(
            executer_detection, image.copy(), requested_mode, confidence
        )
    except RuntimeError as exc:
        # Modèle DNN demandé mais absent : message clair côté client
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - protection générique
        logger.exception("Erreur interne pendant la détection")
        raise HTTPException(
            status_code=500,
            detail="Erreur interne pendant la détection. Consultez les logs du serveur.",
        ) from exc

    ok, buffer = cv2.imencode(".png", annotated)
    if not ok:
        raise HTTPException(status_code=500, detail="Échec de l'encodage PNG.")

    detections_list = [
        {
            "id": det["id"],
            "label": det["type"],
            "score": det["score"],
            "score_kind": det["score_kind"],
            "score_text": det["score_text"],
            "box": list(det["box"]),
            "color": list(det["color"]),
        }
        for det in detections
    ]

    info = detector.get_model_info()

    return JSONResponse(
        {
            "success": True,
            "count": len(detections),
            "messages": [f"{d['type']} - {d['score_text']}" for d in detections],
            "detections": detections_list,
            "mode": mode_utilise,
            "mode_label": (
                "Deep Learning (SSD MobileNet V2)"
                if mode_utilise == "dnn"
                else "OpenCV classique (Haar + HOG/SVM)"
            ),
            "model_name": (
                info["dnn_model"] if mode_utilise == "dnn" else "Haar Cascades + HOG/SVM"
            ),
            "threshold": confidence,
            "threshold_applied": mode_utilise == "dnn",
            "score_policy": info["score_policy"],
            "elapsed_ms": elapsed_ms,
            "image": "data:image/png;base64,"
            + base64.b64encode(buffer).decode("utf-8"),
            "width": int(image.shape[1]),
            "height": int(image.shape[0]),
        }
    )


@app.post("/api/save")
async def save_image(file: UploadFile = File(...)):
    """Sauvegarde une image annotée dans le dossier ``results/``."""
    verifier_type_image(file)
    image = decoder_image(await lire_upload(file))

    filename = f"result_{os.urandom(6).hex()}.png"
    filepath = RESULTS_DIR / filename
    if not cv2.imwrite(str(filepath), image):
        raise HTTPException(status_code=500, detail="Échec de l'enregistrement.")

    # On n'expose jamais le chemin local du serveur, uniquement une URL.
    return JSONResponse(
        {
            "success": True,
            "filename": filename,
            "url": f"/results/{filename}",
        }
    )


@app.get("/api/model-info")
async def model_info():
    """Retourne l'état réel des modèles (classique et Deep Learning)."""
    info = detector.get_model_info()
    return JSONResponse(
        {
            **info,
            "model": info["mode_label"],
            "type": (
                "Deep Learning (SSD MobileNet V2 / COCO)"
                if info["dnn_available"]
                else "Détection classique OpenCV"
            ),
            "detectors": {
                "classique": "Haar Cascades (visages, yeux) + HOG/SVM (personnes)",
                "deep_learning": "SSD MobileNet V2 - 80 classes COCO (optionnel)",
            },
            "note": (
                "Les scores DNN sont des probabilités réelles. "
                "HOG/SVM fournit un score de décision brut, pas une probabilité. "
                "Les cascades Haar ne fournissent aucun score calibré."
            ),
        }
    )


@app.get("/api/health")
async def health():
    """État de santé de l'application et des modèles."""
    info = detector.get_model_info()
    return JSONResponse(
        {
            "status": "ok",
            "version": "3.0.0",
            "mode": info["mode"],
            "dnn_available": info["dnn_available"],
            "models_loaded": info["total_models"],
            "opencv": cv2.__version__,
        }
    )


if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
