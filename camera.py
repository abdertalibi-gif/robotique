"""
camera.py - Module de gestion de la caméra pour RobotVision AI.

Capture le flux vidéo depuis la webcam (ou autre source) en arrière-plan
dans un thread dédié sans bloquer l'interface graphique Tkinter.
Fournit une synchronisation thread-safe avec un verrou (Lock).
"""

import logging
import threading
import time

import cv2

logger = logging.getLogger(__name__)


class CameraThread:
    """Gère la capture vidéo dans un thread séparé avec gestion thread-safe."""

    def __init__(self, source=0, width=640, height=480):
        """
        Initialise le gestionnaire de caméra.

        Args:
            source: Index de la caméra (0 pour la webcam intégrée/par défaut).
            width: Largeur souhaitée du flux vidéo.
            height: Hauteur souhaitée du flux vidéo.
        """
        self.source = source
        self.width = width
        self.height = height
        self.cap = None
        self.running = False
        self._thread = None
        self._lock = threading.Lock()
        self.current_frame = None
        self.fps = 0.0
        self._frame_count = 0
        self._fps_start_time = time.time()

    def start(self):
        """
        Ouvre le périphérique vidéo et démarre le thread de capture.
        Retourne True en cas de succès, False sinon.
        """
        if self.running:
            return True
        # Sous Windows, cv2.CAP_DSHOW accélère grandement l'ouverture de la webcam
        try:
            self.cap = cv2.VideoCapture(self.source, cv2.CAP_DSHOW)
            if not self.cap.isOpened():
                # Fallback standard si CAP_DSHOW échoue
                self.cap.release()
                self.cap = cv2.VideoCapture(self.source)
        except Exception:
            if self.cap is not None:
                self.cap.release()
            self.cap = cv2.VideoCapture(self.source)

        if not self.cap or not self.cap.isOpened():
            logger.error(f"Impossible d'ouvrir la caméra (source {self.source})")
            if self.cap:
                self.cap.release()
                self.cap = None
            return False
        # Configurer la résolution
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.running = True
        self._thread = threading.Thread(target=self._capture_worker, daemon=True)
        self._thread.start()
        logger.info(f"Caméra démarrée sur la source {self.source}")
        return True

    def _capture_worker(self):
        """Boucle de capture vidéo continue en arrière-plan."""
        self._fps_start_time = time.time()
        self._frame_count = 0
        while self.running:
            if not self.cap or not self.cap.isOpened():
                self.running = False
                break
            try:
                ret, frame = self.cap.read()
            except cv2.error as exc:
                logger.error("Lecture caméra interrompue : %s", exc)
                self.running = False
                break
            if ret and frame is not None:
                with self._lock:
                    self.current_frame = frame
                # Calcul dynamique des FPS réels
                self._frame_count += 1
                elapsed = time.time() - self._fps_start_time
                if elapsed >= 1.0:
                    self.fps = round(self._frame_count / elapsed, 1)
                    self._frame_count = 0
                    self._fps_start_time = time.time()
            else:
                time.sleep(0.01)
            # Pause minime pour éviter 100% CPU
            time.sleep(0.005)

    def get_frame(self):
        """
        Retourne une copie de la dernière frame capturée ou None si indisponible.
        Opération thread-safe.
        """
        with self._lock:
            if self.current_frame is not None:
                return self.current_frame.copy()
            return None

    def get_fps(self):
        """Retourne le taux de rafraîchissement actuel (FPS)."""
        return self.fps

    def get_resolution(self):
        """Retourne la résolution actuelle (largeur, hauteur)."""
        with self._lock:
            if self.current_frame is not None:
                h, w = self.current_frame.shape[:2]
                return w, h
        return self.width, self.height

    def stop(self):
        """Arrête la capture vidéo et libère les ressources proprement."""
        self.running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
            self._thread = None
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception as e:
                logger.error(f"Erreur lors de la libération de la caméra : {e}")
            finally:
                self.cap = None
        with self._lock:
            self.current_frame = None
        self.fps = 0.0
        logger.info("Caméra arrêtée avec succès.")

    def is_running(self):
        """Indique si la caméra est active."""
        return self.running and (self.cap is not None and self.cap.isOpened())
