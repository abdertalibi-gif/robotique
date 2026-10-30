"""
detector.py - Moteur de détection d'objets pour RobotVision AI.

Le module propose deux familles de détecteurs :

1. Détection classique OpenCV (toujours disponible) :
   - Haar Cascades : visages et yeux ;
   - HOG + SVM : personnes.

2. Détection Deep Learning (optionnelle) :
   - SSD MobileNet V2 entraîné sur COCO, exécuté avec le module
     ``cv2.dnn`` d'OpenCV. Le modèle n'est PAS téléchargé automatiquement.
     Voir ``scripts/telecharger_modele_ssd.py`` et le README.

Transparence des scores :
- DNN SSD : le score est la probabilité softmax réelle produite par le
  réseau (0 à 1), affichée en pourcentage.
- HOG/SVM : la valeur retournée est la sortie brute de la fonction de
  décision SVM. Ce n'est PAS une probabilité ; elle est affichée comme
  « score SVM » et non comme un pourcentage.
- Haar Cascades : OpenCV ne fournit aucun score calibré. On affiche donc
  « Score non disponible » plutôt que d'inventer un pourcentage.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Traduction française des classes COCO les plus courantes.
# Les classes absentes de ce dictionnaire restent affichées en anglais.
COCO_FR = {
    "person": "Personne",
    "bicycle": "Vélo",
    "car": "Voiture",
    "motorcycle": "Moto",
    "airplane": "Avion",
    "bus": "Bus",
    "train": "Train",
    "truck": "Camion",
    "boat": "Bateau",
    "traffic light": "Feu de circulation",
    "fire hydrant": "Borne incendie",
    "stop sign": "Panneau STOP",
    "parking meter": "Parcmètre",
    "bench": "Banc",
    "bird": "Oiseau",
    "cat": "Chat",
    "dog": "Chien",
    "horse": "Cheval",
    "sheep": "Mouton",
    "cow": "Vache",
    "elephant": "Éléphant",
    "bear": "Ours",
    "zebra": "Zèbre",
    "giraffe": "Girafe",
    "backpack": "Sac à dos",
    "umbrella": "Parapluie",
    "handbag": "Sac à main",
    "tie": "Cravate",
    "suitcase": "Valise",
    "frisbee": "Frisbee",
    "skis": "Skis",
    "snowboard": "Snowboard",
    "sports ball": "Ballon",
    "kite": "Cerf-volant",
    "baseball bat": "Bat de baseball",
    "baseball glove": "Gant de baseball",
    "skateboard": "Skateboard",
    "surfboard": "Planche de surf",
    "tennis racket": "Raquette de tennis",
    "bottle": "Bouteille",
    "wine glass": "Verre à vin",
    "cup": "Tasse",
    "fork": "Fourchette",
    "knife": "Couteau",
    "spoon": "Cuillère",
    "bowl": "Bol",
    "banana": "Banane",
    "apple": "Pomme",
    "sandwich": "Sandwich",
    "orange": "Orange",
    "broccoli": "Brocoli",
    "carrot": "Carotte",
    "hot dog": "Hot-dog",
    "pizza": "Pizza",
    "donut": "Beignet",
    "cake": "Gâteau",
    "chair": "Chaise",
    "couch": "Canapé",
    "potted plant": "Plante en pot",
    "bed": "Lit",
    "dining table": "Table",
    "toilet": "Toilettes",
    "tv": "Téléviseur",
    "laptop": "Ordinateur portable",
    "mouse": "Souris",
    "remote": "Télécommande",
    "keyboard": "Clavier",
    "cell phone": "Téléphone",
    "microwave": "Micro-ondes",
    "oven": "Four",
    "toaster": "Grille-pain",
    "sink": "Évier",
    "refrigerator": "Réfrigérateur",
    "book": "Livre",
    "clock": "Horloge",
    "vase": "Vase",
    "scissors": "Ciseaux",
    "teddy bear": "Nounours",
    "hair drier": "Sèche-cheveux",
    "toothbrush": "Brosse à dents",
}

# Liste officielle des 91 étiquettes du modèle SSD MobileNet COCO
# (index 0 = arrière-plan, utilisé par l'API TensorFlow Object Detection).
COCO_LABELS = [
    "background", "person", "bicycle", "car", "motorcycle", "airplane",
    "bus", "train", "truck", "boat", "traffic light", "fire hydrant",
    "street sign", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
    "hat", "backpack", "umbrella", "shoe", "eye glasses", "handbag", "tie",
    "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "plate", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "mirror", "dining table", "window",
    "desk", "toilet", "door", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "blender", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush",
]

# Palette BGR utilisée pour dessiner les boîtes des classes COCO.
PALETTE = [
    (59, 130, 246), (34, 197, 94), (168, 85, 247), (249, 115, 22),
    (6, 182, 212), (236, 72, 153), (234, 179, 8), (132, 204, 22),
    (244, 63, 94), (20, 184, 166), (139, 92, 246), (251, 191, 36),
]

# Nom du fichier de configuration attendu par cv2.dnn.readNetFromTensorflow.
DNN_DIR_NAME = "dnn"


class ObjectDetector:
    """Moteur de détection visuelle basé sur OpenCV.

    Args:
        models_dir: dossier contenant les cascades Haar et, éventuellement,
            un sous-dossier ``dnn`` avec le modèle SSD.
        dnn_score_threshold: seuil de probabilité minimal pour le modèle DNN
            (0.5 par défaut, valeur usuelle pour SSD MobileNet).
    """

    def __init__(self, models_dir=None, dnn_score_threshold=0.5):
        self.models_dir = (
            Path(models_dir) if models_dir is not None
            else Path(__file__).resolve().parent / "models"
        )
        self.dnn_score_threshold = float(dnn_score_threshold)

        # Détecteurs classiques
        self.face_cascade = None
        self.eye_cascade = None
        self.car_cascade = None
        self.fullbody_cascade = None
        self.hog_people = None

        # Détecteur Deep Learning (optionnel)
        self.dnn_net = None
        self.dnn_model_name = None
        self.dnn_error = None
        self._dnn_lock = threading.Lock()

        # Mode réellement utilisé lors du dernier appel à detect()
        self.last_mode = "classique"

        self._load_models()

    # ------------------------------------------------------------------
    # Chargement des modèles
    # ------------------------------------------------------------------

    def _load_models(self):
        """Charge les cascades Haar, le détecteur HOG puis le modèle DNN."""
        self._load_haar_models()
        self._load_hog_detector()
        self._load_dnn_model()

    def _load_haar_models(self):
        """Charge les cascades Haar présentes dans le dossier ``models``."""
        cascades = {
            "face_cascade": "haarcascade_frontalface_default.xml",
            "eye_cascade": "haarcascade_eye.xml",
            "car_cascade": "haarcascade_car.xml",
            "fullbody_cascade": "haarcascade_fullbody.xml",
        }
        for attr, filename in cascades.items():
            path = self.models_dir / filename
            if not path.exists():
                logger.info("Cascade absente (facultatif) : %s", filename)
                continue
            cascade = cv2.CascadeClassifier(str(path))
            if cascade.empty():
                logger.warning("Cascade illisible : %s", filename)
                continue
            setattr(self, attr, cascade)
            logger.info("Cascade chargée : %s", filename)

    def _load_hog_detector(self):
        """Initialise le détecteur HOG/SVM de piétons fourni par OpenCV."""
        try:
            hog = cv2.HOGDescriptor()
            hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
            self.hog_people = hog
            logger.info("Détecteur HOG/SVM (personnes) initialisé.")
        except Exception as exc:  # pragma: no cover - dépend de l'installation
            logger.warning("Impossible d'initialiser HOG : %s", exc)

    def _load_dnn_model(self):
        """Charge le modèle SSD MobileNet si l'utilisateur l'a installé.

        Le programme ne télécharge rien : il cherche une paire
        ``*.pb`` + ``*.pbtxt`` dans ``models/dnn``. En l'absence de modèle,
        le mode classique reste disponible et l'erreur est exposée dans
        ``get_model_info()``.
        """
        dnn_dir = self.models_dir / DNN_DIR_NAME
        if not dnn_dir.exists():
            self.dnn_error = (
                "Modèle Deep Learning non installé. "
                "Voir scripts/telecharger_modele_ssd.py et le README."
            )
            return

        pb_files = sorted(dnn_dir.glob("*.pb"))
        pbtxt_files = sorted(dnn_dir.glob("*.pbtxt"))
        if not pb_files or not pbtxt_files:
            self.dnn_error = (
                "Dossier models/dnn présent mais incomplet "
                "(frozen_inference_graph.pb + *.pbtxt requis)."
            )
            return

        try:
            net = cv2.dnn.readNetFromTensorflow(str(pb_files[0]), str(pbtxt_files[0]))
            # Backend OpenCV, cible CPU par défaut. On ne force pas
            # DNN_TARGET_CPU : OpenCV 5 émet un avertissement inutile avec le
            # nouveau moteur de graphe, alors que le CPU reste le défaut.
            net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self.dnn_net = net
            self.dnn_model_name = pb_files[0].stem
            logger.info("Modèle DNN chargé : %s", self.dnn_model_name)
        except Exception as exc:
            self.dnn_net = None
            self.dnn_error = f"Échec du chargement du modèle DNN : {exc}"
            logger.warning(self.dnn_error)

    # ------------------------------------------------------------------
    # Informations sur les modèles
    # ------------------------------------------------------------------

    def get_available_detectors(self):
        """Retourne la liste lisible des détecteurs actifs."""
        available = []
        if self.face_cascade is not None:
            available.append("Visages (Haar)")
        if self.eye_cascade is not None:
            available.append("Yeux (Haar)")
        if self.hog_people is not None:
            available.append("Personnes (HOG/SVM)")
        if self.car_cascade is not None:
            available.append("Véhicules (Haar)")
        if self.fullbody_cascade is not None:
            available.append("Silhouettes (Haar)")
        if self.dnn_net is not None:
            available.append("80 classes COCO (SSD MobileNet V2)")
        return available

    @property
    def dnn_available(self):
        """Indique si le modèle Deep Learning est chargé."""
        return self.dnn_net is not None

    def get_model_info(self):
        """Retourne un dictionnaire décrivant l'état réel du moteur."""
        estimators = self.get_available_detectors()
        if self.dnn_available:
            mode = "deep_learning"
            mode_label = "Deep Learning (SSD MobileNet V2 / COCO)"
            architecture = "SSD MobileNet V2 (TensorFlow) exécuté via OpenCV DNN"
            backend = "OpenCV DNN - CPU"
            frameworks = ["OpenCV (exécution)", "TensorFlow (entraînement du modèle)"]
        else:
            mode = "classique"
            mode_label = "OpenCV classique (Haar + HOG/SVM)"
            architecture = "Haar Cascades et HOG/SVM"
            backend = f"OpenCV {cv2.__version__}"
            frameworks = ["OpenCV (exécution)"]

        return {
            "name": "RobotVision AI - Moteur de détection",
            "mode": mode,
            "mode_label": mode_label,
            "architecture": architecture,
            "backend": backend,
            "frameworks": frameworks,
            "active_classes": ", ".join(estimators) if estimators else "Aucun modèle chargé",
            "total_models": len(estimators),
            "available_detectors": estimators,
            "models": self.get_models_status(),
            "threshold_support": {
                "dnn": self.dnn_available,
                "hog": False,
                "haar": False,
                "note": "Le seuil de confiance ne s'applique qu'au modèle Deep Learning.",
            },
            "dnn_available": self.dnn_available,
            "dnn_model": self.dnn_model_name,
            "dnn_error": self.dnn_error,
            "score_policy": (
                "DNN : probabilité softmax réelle. "
                "HOG/SVM : score de décision brut (pas un pourcentage). "
                "Haar : aucun score calibré disponible."
            ),
        }

    def get_models_status(self):
        """Liste centralisée des modèles attendus et de leur état réel."""
        return [
            {
                "id": "haar_face",
                "name": "Haar Cascade - visages",
                "family": "OpenCV classique",
                "loaded": self.face_cascade is not None,
                "classes": 1,
                "file": "haarcascade_frontalface_default.xml",
                "note": "Détection frontale, sensible à l'éclairage.",
            },
            {
                "id": "haar_eye",
                "name": "Haar Cascade - yeux",
                "family": "OpenCV classique",
                "loaded": self.eye_cascade is not None,
                "classes": 1,
                "file": "haarcascade_eye.xml",
                "note": "Recherche limitée aux visages détectés.",
            },
            {
                "id": "hog_people",
                "name": "HOG + SVM - personnes",
                "family": "OpenCV classique",
                "loaded": self.hog_people is not None,
                "classes": 1,
                "file": "Détecteur intégré à OpenCV",
                "note": "Retourne un score SVM brut, pas une probabilité.",
            },
            {
                "id": "ssd_mobilenet_v2",
                "name": "SSD MobileNet V2 - COCO",
                "family": "Deep Learning",
                "loaded": self.dnn_available,
                "classes": 80 if self.dnn_available else 0,
                "file": "models/dnn/frozen_inference_graph.pb",
                "note": self.dnn_error or "Probabilités softmax réelles, 80 classes.",
            },
            {
                "id": "yolo",
                "name": "YOLO (non installé)",
                "family": "Deep Learning",
                "loaded": False,
                "classes": 0,
                "file": "Aucun fichier ONNX détecté",
                "note": (
                    "Non pris en charge par cette version : aucune dépendance YOLO "
                    "n'est installée. Le projet n'annonce donc pas YOLO comme actif."
                ),
            },
        ]

    # ------------------------------------------------------------------
    # Détection
    # ------------------------------------------------------------------

    def detect(self, image, mode="auto", score_threshold=None):
        """Analyse une image BGR et retourne les détections réelles.

        Args:
            image: image OpenCV au format BGR.
            mode: ``auto`` (DNN si installé, sinon classique), ``classique``
                ou ``dnn``. Demander ``dnn`` sans modèle installé lève une
                ``RuntimeError`` explicite.
            score_threshold: seuil de probabilité (0 à 1) appliqué uniquement
                au modèle DNN. ``None`` utilise le seuil par défaut du détecteur.

        Returns:
            Tuple ``(annotated, detections, elapsed_ms)``. Chaque détection
            est un dictionnaire :
            ``{id, type, score, score_kind, score_text, box, color}``.
            ``score_kind`` vaut ``probability``, ``svm_score`` ou ``None``.
        """
        if image is None or getattr(image, "size", 0) == 0:
            return image, [], 0.0

        if score_threshold is not None:
            score_threshold = float(score_threshold)
            if not 0.0 <= score_threshold <= 1.0:
                raise ValueError("Le seuil de confiance doit être compris entre 0 et 1.")

        start = time.perf_counter()
        annotated = image.copy()
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        use_dnn = self._resolve_mode(mode)

        detections = []
        if use_dnn:
            detections = self._detect_dnn(image, score_threshold)
        else:
            detections = self._detect_classical(image, gray)
            detections = self._deduplicate(detections)

        # Numérotation finale homogène
        for index, det in enumerate(detections, start=1):
            det["id"] = index

        self._draw_annotations(annotated, detections)

        self.last_mode = "dnn" if use_dnn else "classique"
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 1)
        return annotated, detections, elapsed_ms

    def _resolve_mode(self, mode):
        """Détermine si le mode DNN doit être utilisé."""
        normalized = (mode or "auto").strip().lower()
        if normalized in {"classique", "classic", "opencv", "haar"}:
            return False
        if normalized in {"dnn", "deep", "deep_learning", "deep-learning"}:
            if not self.dnn_available:
                raise RuntimeError(
                    "Le modèle Deep Learning n'est pas installé. "
                    "Utilisez le mode classique ou lancez "
                    "scripts/telecharger_modele_ssd.py."
                )
            return True
        # auto (ou valeur inconnue) : DNN si possible, sinon classique
        return self.dnn_available

    # -- Détection Deep Learning ---------------------------------------

    def _detect_dnn(self, image, score_threshold=None):
        """Détection SSD MobileNet V2 (80 classes COCO) via cv2.dnn."""
        if self.dnn_net is None:
            raise RuntimeError(
                "Le modèle Deep Learning n'est pas chargé. "
                "Utilisez le mode classique ou installez le modèle SSD."
            )

        threshold = (
            self.dnn_score_threshold if score_threshold is None
            else float(score_threshold)
        )
        height, width = image.shape[:2]
        blob = cv2.dnn.blobFromImage(
            image,
            scalefactor=1.0,
            size=(300, 300),
            mean=(0, 0, 0),
            swapRB=True,
            crop=False,
        )
        # Un objet cv2.dnn.Net ne doit pas être utilisé par deux threads
        # simultanément (setInput + forward forment une opération unique).
        with self._dnn_lock:
            self.dnn_net.setInput(blob)
            output = self.dnn_net.forward()

        raw = []
        for i in range(output.shape[2]):
            score = float(output[0, 0, i, 2])
            if score < threshold:
                continue
            class_id = int(output[0, 0, i, 1])
            if class_id <= 0 or class_id >= len(COCO_LABELS):
                continue
            x1 = int(output[0, 0, i, 3] * width)
            y1 = int(output[0, 0, i, 4] * height)
            x2 = int(output[0, 0, i, 5] * width)
            y2 = int(output[0, 0, i, 6] * height)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(width, x2), min(height, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            raw.append((class_id, score, (x1, y1, x2 - x1, y2 - y1)))

        detections = []
        # Suppression des doublons classe par classe
        for class_id in sorted({item[0] for item in raw}):
            items = [item for item in raw if item[0] == class_id]
            boxes = [list(item[2]) for item in items]
            scores = [item[1] for item in items]
            keep = cv2.dnn.NMSBoxes(
                boxes, scores,
                score_threshold=threshold,
                nms_threshold=0.4,
            )
            for idx in np.array(keep).flatten().tolist():
                _, score, box = items[int(idx)]
                english = COCO_LABELS[class_id]
                label = COCO_FR.get(english, english)
                detections.append(
                    self._make_detection(
                        label=label,
                        score=score,
                        score_kind="probability",
                        box=box,
                        color=PALETTE[class_id % len(PALETTE)],
                    )
                )

        # Tri : score décroissant pour un affichage stable
        detections.sort(key=lambda d: d["score"] or 0.0, reverse=True)
        return detections

    # -- Détection classique -------------------------------------------

    def _detect_classical(self, image, gray):
        """Détection Haar (visages/yeux) + HOG/SVM (personnes)."""
        detections = []
        faces = []

        if self.face_cascade is not None:
            try:
                rects = self.face_cascade.detectMultiScale(
                    gray,
                    scaleFactor=1.15,
                    minNeighbors=5,
                    minSize=(40, 40),
                )
                for (x, y, w, h) in rects:
                    faces.append((int(x), int(y), int(w), int(h)))
                    detections.append(
                        self._make_detection(
                            label="Visage",
                            score=None,
                            score_kind=None,
                            box=(x, y, w, h),
                            color=(59, 130, 246),
                        )
                    )
            except cv2.error as exc:
                logger.warning("Erreur détection visages : %s", exc)

        if self.eye_cascade is not None:
            for (fx, fy, fw, fh) in faces:
                roi = gray[fy:fy + int(fh * 0.65), fx:fx + fw]
                if roi.size == 0:
                    continue
                try:
                    eyes = self.eye_cascade.detectMultiScale(
                        roi,
                        scaleFactor=1.12,
                        minNeighbors=6,
                        minSize=(15, 15),
                        maxSize=(max(16, int(fw * 0.4)), max(16, int(fh * 0.4))),
                    )
                except cv2.error as exc:
                    logger.debug("Erreur détection yeux : %s", exc)
                    continue
                for (ex, ey, ew, eh) in eyes[:2]:
                    detections.append(
                        self._make_detection(
                            label="Œil",
                            score=None,
                            score_kind=None,
                            box=(fx + ex, fy + ey, ew, eh),
                            color=(34, 197, 94),
                        )
                    )

        if self.car_cascade is not None:
            try:
                cars = self.car_cascade.detectMultiScale(gray, 1.1, 4, minSize=(40, 40))
                for (x, y, w, h) in cars:
                    detections.append(
                        self._make_detection(
                            label="Voiture",
                            score=None,
                            score_kind=None,
                            box=(x, y, w, h),
                            color=(168, 85, 247),
                        )
                    )
            except cv2.error as exc:
                logger.warning("Erreur détection véhicules : %s", exc)

        if self.fullbody_cascade is not None:
            try:
                bodies = self.fullbody_cascade.detectMultiScale(gray, 1.1, 3, minSize=(40, 80))
                for (x, y, w, h) in bodies:
                    detections.append(
                        self._make_detection(
                            label="Silhouette",
                            score=None,
                            score_kind=None,
                            box=(x, y, w, h),
                            color=(249, 115, 22),
                        )
                    )
            except cv2.error as exc:
                logger.warning("Erreur détection silhouettes : %s", exc)

        if self.hog_people is not None:
            detections.extend(self._detect_hog_people(image, faces))

        return detections

    def _detect_hog_people(self, image, faces):
        """Détecte les personnes avec HOG/SVM et retourne de vraies sorties SVM."""
        height, width = image.shape[:2]
        scale = 400.0 / max(height, width) if max(height, width) > 400 else 1.0
        work = (
            cv2.resize(image, (int(width * scale), int(height * scale)))
            if scale < 1.0 else image
        )

        try:
            boxes, weights = self.hog_people.detectMultiScale(
                work, winStride=(8, 8), padding=(8, 8), scale=1.05
            )
        except cv2.error as exc:
            logger.warning("Erreur détection HOG : %s", exc)
            return []

        candidates = []
        for (bx, by, bw, bh), weight in zip(boxes, weights):
            value = float(np.ravel(weight)[0])
            x = int(bx / scale)
            y = int(by / scale)
            w = int(bw / scale)
            h = int(bh / scale)

            # Éviter une personne déjà couverte par un visage détecté
            if any(
                x <= fx and y <= fy and x + w >= fx + fw and y + h >= fy + fh
                for (fx, fy, fw, fh) in faces
            ):
                continue
            candidates.append((value, (x, y, w, h)))

        if not candidates:
            return []

        # NMS sur les boîtes HOG (seuil de recouvrement 40 %).
        # On utilise notre propre NMS : les scores SVM peuvent être négatifs,
        # ce qui n'est pas prévu par la sémantique de cv2.dnn.NMSBoxes.
        boxes_list = [list(box) for _, box in candidates]
        scores_list = [value for value, _ in candidates]
        keep = self._nms_indices(boxes_list, scores_list, iou_threshold=0.4)

        detections = []
        for idx in keep:
            value, box = candidates[idx]
            detections.append(
                self._make_detection(
                    label="Personne",
                    score=round(value, 3),
                    score_kind="svm_score",
                    box=box,
                    color=(234, 179, 8),
                )
            )
        return detections

    # ------------------------------------------------------------------
    # Utilitaires
    # ------------------------------------------------------------------

    def _make_detection(self, label, score, score_kind, box, color):
        """Construit un dictionnaire de détection homogène."""
        return {
            "id": 0,
            "type": label,
            "score": score,
            "score_kind": score_kind,
            "score_text": self.format_score(score, score_kind),
            "box": (int(box[0]), int(box[1]), int(box[2]), int(box[3])),
            "color": color,
        }

    @staticmethod
    def format_score(score, score_kind):
        """Formate un score sans jamais inventer de pourcentage."""
        if score is None:
            return "Score non disponible"
        if score_kind == "probability":
            return f"{score * 100:.1f} %"
        if score_kind == "svm_score":
            return f"Score SVM {score:+.2f}"
        return "Score non disponible"

    def _deduplicate(self, detections, iou_threshold=0.5):
        """Supprime les boîtes quasiment identiques d'une même classe."""
        result = []
        for det in detections:
            duplicate = False
            for kept in result:
                if kept["type"] != det["type"]:
                    continue
                if self._iou(kept["box"], det["box"]) >= iou_threshold:
                    duplicate = True
                    # Conserver le score le plus élevé lorsqu'il existe
                    if det["score"] is not None and (
                        kept["score"] is None or det["score"] > kept["score"]
                    ):
                        kept.update(det)
                    break
            if not duplicate:
                result.append(det)
        return result

    def _nms_indices(self, boxes, scores, iou_threshold=0.4):
        """Suppression non maximale déterministe, indépendante du signe du score.

        Retourne les indices des boîtes conservées, triées par score décroissant.
        """
        ordre = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        conserves = []
        while ordre:
            courant = ordre.pop(0)
            conserves.append(courant)
            ordre = [
                index for index in ordre
                if self._iou(boxes[courant], boxes[index]) < iou_threshold
            ]
        return conserves

    @staticmethod
    def _iou(box_a, box_b):
        """Calcule l'intersection over union de deux boîtes (x, y, w, h)."""
        ax, ay, aw, ah = box_a
        bx, by, bw, bh = box_b
        x1 = max(ax, bx)
        y1 = max(ay, by)
        x2 = min(ax + aw, bx + bw)
        y2 = min(ay + ah, by + bh)
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        if inter == 0:
            return 0.0
        union = aw * ah + bw * bh - inter
        return inter / union if union else 0.0

    def _draw_annotations(self, image, detections):
        """Dessine des boîtes et étiquettes lisibles sur l'image.

        Les couleurs sont stockées en RGB (format du frontend web) et
        converties en BGR pour OpenCV au moment du dessin.
        """
        for det in detections:
            x, y, w, h = det["box"]
            color = tuple(int(c) for c in reversed(det["color"]))
            label = self._badge_text(det)

            cv2.rectangle(image, (x, y), (x + w, y + h), color, 2, cv2.LINE_AA)

            # Coins accentués (style réticule)
            corner = min(18, max(6, int(min(w, h) * 0.18)))
            for start, end in (
                ((x, y), (x + corner, y)), ((x, y), (x, y + corner)),
                ((x + w, y), (x + w - corner, y)), ((x + w, y), (x + w, y + corner)),
                ((x, y + h), (x + corner, y + h)), ((x, y + h), (x, y + h - corner)),
                ((x + w, y + h), (x + w - corner, y + h)),
                ((x + w, y + h), (x + w, y + h - corner)),
            ):
                cv2.line(image, start, end, color, 3, cv2.LINE_AA)

            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.48
            thickness = 1
            (text_w, text_h), _ = cv2.getTextSize(label, font, font_scale, thickness)

            # Petits objets (yeux) : étiquette à l'intérieur de la boîte
            if h < 70 or w < 90:
                badge_top = min(image.shape[0] - text_h - 6, y + 2)
            else:
                badge_top = max(0, y - text_h - 8)
            badge_bottom = badge_top + text_h + 6
            badge_right = min(image.shape[1] - 1, x + text_w + 12)

            cv2.rectangle(image, (x, badge_top), (badge_right, badge_bottom), color, -1)
            cv2.putText(
                image,
                label,
                (x + 6, badge_bottom - 5),
                font,
                font_scale,
                (255, 255, 255),
                thickness,
                cv2.LINE_AA,
            )

    @staticmethod
    def _badge_text(det):
        """Version courte de l'étiquette dessinée sur l'image."""
        if det["score"] is None:
            return f"{det['type']} - n/d"
        if det["score_kind"] == "probability":
            return f"{det['type']} - {det['score'] * 100:.0f} %"
        return f"{det['type']} - SVM {det['score']:+.2f}"


def demo_detection(image, mode="auto", score_threshold=None):
    """Compatibilité : détecte et retourne (image annotée, compte, messages)."""
    detector = ObjectDetector()
    annotated, detections, _ = detector.detect(
        image, mode=mode, score_threshold=score_threshold
    )
    messages = [f"{d['type']} - {d['score_text']}" for d in detections]
    return annotated, len(detections), messages
