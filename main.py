"""
main.py - Interface de bureau RobotVision AI (Tkinter + OpenCV).

Interface alternative à l'application web (app.py). Elle offre le même
moteur de détection : mode classique OpenCV (Haar + HOG/SVM) ou mode Deep
Learning optionnel (SSD MobileNet V2) si le modèle est installé.

Lancement :  python main.py
"""

import logging
import queue
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

# Imports locaux du projet
from camera import CameraThread
from detector import ObjectDetector

logger = logging.getLogger(__name__)


class RobotVisionAI:
    """Application principale RobotVision AI avec interface moderne bleu foncé."""
    def __init__(self, root):
        self.root = root
        self.root.title("RobotVision AI - Vision Robotique & Détection d'Objets")
        self.root.geometry("1280x860")
        self.root.minsize(1080, 720)

        # Thème Moderne Bleu Foncé
        self.colors = {
            "bg_dark": "#0a1128",        # Bleu nuit profond
            "bg_card": "#121d3a",        # Bleu carte / panneau
            "bg_card_inner": "#18264c",  # Cartes intérieures
            "bg_viewport": "#050914",    # Zone d'affichage écran
            "border": "#223565",         # Bordure subtile
            "text_white": "#ffffff",     # Texte blanc
            "text_light": "#e2e8f0",     # Texte clair
            "text_muted": "#8fa0c0",     # Texte estompé
            "accent_blue": "#2563eb",    # Bleu primaire
            "accent_blue_hover": "#1d4ed8",
            "accent_teal": "#0d9488",    # Teal pour caméra
            "accent_teal_hover": "#0f766e",
            "accent_purple": "#7c3aed",  # Violet pour détection
            "accent_purple_hover": "#6d28d9",
            "accent_red": "#ef4444",     # Rouge arrêt / inactif
            "accent_red_hover": "#dc2626",
            "accent_amber": "#f59e0b",   # Ambre pour enregistrement
            "accent_amber_hover": "#d97706",
            "accent_green": "#10b981",   # Vert statut actif
            "accent_cyan": "#06b6d4"     # Cyan tech
        }

        self.root.configure(bg=self.colors["bg_dark"])

        # Moteur d'IA et Caméra
        self.detector = ObjectDetector()
        self.camera = None

        # Mode de détection courant ("auto", "classique" ou "dnn")
        self.detection_mode = tk.StringVar(value="auto")

        # Variables d'état
        self.current_image = None        # Image BGR source
        self.displayed_image = None      # Image BGR annotée actuellement affichée
        self.latest_detections = []      # Liste des détections réelles du modèle
        self.inference_time_ms = 0.0     # Temps d'exécution de la détection
        self.camera_active = False       # État de la caméra
        self.continuous_detect = False   # Détection continue sur flux caméra
        self.is_detecting = False        # Verrou non bloquant pour le thread IA
        self._photo_cache = None         # Référence ImageTk pour éviter le Garbage Collector
        self._live_annotated = None      # Dernière frame caméra annotée
        self._detection_queue = queue.Queue()  # Communication thread -> interface

        # Configuration des styles ttk
        self._setup_styles()

        # Construction de l'interface
        self._build_interface()

        # Fermeture propre
        self.root.protocol("WM_DELETE_WINDOW", self._on_closing)

        # Boucle de rafraîchissement vidéo (30 FPS)
        self.root.after(30, self._video_refresh_loop)

    def _setup_styles(self):
        """Configure les composants graphiques ttk pour le thème sombre."""
        self.style = ttk.Style()
        self.style.theme_use("clam")

        # Treeview (Tableau des détections)
        self.style.configure(
            "Detection.Treeview",
            background=self.colors["bg_card_inner"],
            foreground=self.colors["text_light"],
            fieldbackground=self.colors["bg_card_inner"],
            rowheight=26,
            font=("Segoe UI", 9),
            borderwidth=0
        )
        self.style.map(
            "Detection.Treeview",
            background=[("selected", self.colors["accent_blue"])],
            foreground=[("selected", self.colors["text_white"])]
        )

        # En-têtes du Treeview
        self.style.configure(
            "Detection.Treeview.Heading",
            background=self.colors["border"],
            foreground=self.colors["text_white"],
            font=("Segoe UI", 9, "bold"),
            relief="flat",
            padding=4
        )
        self.style.map(
            "Detection.Treeview.Heading",
            background=[("active", self.colors["accent_blue"])]
        )

        # Scrollbar sombre
        self.style.configure(
            "Dark.Vertical.TScrollbar",
            background=self.colors["bg_card"],
            troughcolor=self.colors["bg_viewport"],
            bordercolor=self.colors["border"],
            arrowcolor=self.colors["text_muted"]
        )

        # Liste déroulante du mode de détection (thème sombre)
        self.style.configure(
            "TCombobox",
            fieldbackground=self.colors["bg_card_inner"],
            background=self.colors["bg_card_inner"],
            foreground=self.colors["text_light"],
            arrowcolor=self.colors["text_light"],
            bordercolor=self.colors["border"],
            selectbackground=self.colors["accent_blue"],
            selectforeground=self.colors["text_white"]
        )
        self.style.map(
            "TCombobox",
            fieldbackground=[("readonly", self.colors["bg_card_inner"])],
            foreground=[("readonly", self.colors["text_light"])]
        )
        self.root.option_add("*TCombobox*Listbox.background", self.colors["bg_card_inner"])
        self.root.option_add("*TCombobox*Listbox.foreground", self.colors["text_light"])
        self.root.option_add("*TCombobox*Listbox.selectBackground", self.colors["accent_blue"])

    def _build_interface(self):
        """Construit l'ensemble de l'interface graphique."""
        # 1. En-tête supérieur
        self._build_header()

        # 2. Zone centrale (2 colonnes)
        content_frame = tk.Frame(self.root, bg=self.colors["bg_dark"], padx=14, pady=10)
        content_frame.pack(fill=tk.BOTH, expand=True)

        # Colonne de Gauche : Barre latérale (Contrôles, Statut, Infos IA)
        sidebar = tk.Frame(content_frame, bg=self.colors["bg_dark"], width=310)
        sidebar.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 14))
        sidebar.pack_propagate(False)

        self._build_controls_card(sidebar)
        self._build_camera_status_card(sidebar)
        self._build_model_info_card(sidebar)

        # Colonne de Droite : Zone d'affichage et Tableau des résultats
        display_panel = tk.Frame(content_frame, bg=self.colors["bg_dark"])
        display_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self._build_viewport(display_panel)
        self._build_results_card(display_panel)

    def _build_header(self):
        """Bannière supérieure avec titre et badges."""
        header = tk.Frame(
            self.root,
            bg=self.colors["bg_card"],
            height=58,
            padx=18,
            pady=8,
            highlightbackground=self.colors["border"],
            highlightthickness=1
        )
        header.pack(side=tk.TOP, fill=tk.X)

        # Titre et Sous-titre
        title_box = tk.Frame(header, bg=self.colors["bg_card"])
        title_box.pack(side=tk.LEFT)

        tk.Label(
            title_box,
            text="🤖 RobotVision AI",
            font=("Segoe UI", 15, "bold"),
            bg=self.colors["bg_card"],
            fg=self.colors["text_white"]
        ).pack(anchor="w")

        tk.Label(
            title_box,
            text="Vision par Ordinateur & Détection d'Objets en Temps Réel",
            font=("Segoe UI", 8),
            bg=self.colors["bg_card"],
            fg=self.colors["accent_cyan"]
        ).pack(anchor="w")

        # Badges d'information
        badges_box = tk.Frame(header, bg=self.colors["bg_card"])
        badges_box.pack(side=tk.RIGHT)

        nb_modeles = len(self.detector.get_available_detectors())
        tk.Label(
            badges_box,
            text=f"● {nb_modeles} MODÈLE(S) ACTIF(S)",
            font=("Segoe UI", 8, "bold"),
            bg="#064e3b",
            fg="#6ee7b7",
            padx=8,
            pady=3
        ).pack(side=tk.RIGHT, padx=4)

        tk.Label(
            badges_box,
            text=f"OPENCV {cv2.__version__}",
            font=("Segoe UI", 8, "bold"),
            bg="#1e3a8a",
            fg="#93c5fd",
            padx=8,
            pady=3
        ).pack(side=tk.RIGHT, padx=4)

    def _make_card(self, parent, title):
        """Utilitaire pour créer une carte moderne avec bordure et titre."""
        card = tk.Frame(
            parent,
            bg=self.colors["bg_card"],
            highlightbackground=self.colors["border"],
            highlightthickness=1,
            padx=12,
            pady=10
        )
        card.pack(fill=tk.X, pady=(0, 10))

        tk.Label(
            card,
            text=title,
            font=("Segoe UI", 10, "bold"),
            bg=self.colors["bg_card"],
            fg=self.colors["accent_cyan"],
            anchor="w"
        ).pack(fill=tk.X, pady=(0, 8))

        return card

    def _build_controls_card(self, parent):
        """Crée les 5 boutons fonctionnels demandés."""
        card = self._make_card(parent, "⚡ ACTIONS & CONTRÔLES")

        btn_font = ("Segoe UI", 9, "bold")

        # 1. Ouvrir une image
        self.btn_open = tk.Button(
            card,
            text="📁  Ouvrir une image",
            font=btn_font,
            bg=self.colors["accent_blue"],
            fg=self.colors["text_white"],
            activebackground=self.colors["accent_blue_hover"],
            activeforeground=self.colors["text_white"],
            relief="flat",
            cursor="hand2",
            padx=10,
            pady=7,
            command=self._open_image
        )
        self.btn_open.pack(fill=tk.X, pady=3)

        # 2. Activer la caméra
        self.btn_camera = tk.Button(
            card,
            text="📹  Activer la caméra",
            font=btn_font,
            bg=self.colors["accent_teal"],
            fg=self.colors["text_white"],
            activebackground=self.colors["accent_teal_hover"],
            activeforeground=self.colors["text_white"],
            relief="flat",
            cursor="hand2",
            padx=10,
            pady=7,
            command=self._start_camera
        )
        self.btn_camera.pack(fill=tk.X, pady=3)

        # 3. Détecter les objets
        self.btn_detect = tk.Button(
            card,
            text="🔍  Détecter les objets",
            font=btn_font,
            bg=self.colors["accent_purple"],
            fg=self.colors["text_white"],
            activebackground=self.colors["accent_purple_hover"],
            activeforeground=self.colors["text_white"],
            relief="flat",
            cursor="hand2",
            state=tk.DISABLED,
            padx=10,
            pady=7,
            command=self._detect_objects
        )
        self.btn_detect.pack(fill=tk.X, pady=3)

        # 4. Arrêter la caméra
        self.btn_stop = tk.Button(
            card,
            text="⏹️  Arrêter la caméra",
            font=btn_font,
            bg=self.colors["accent_red"],
            fg=self.colors["text_white"],
            activebackground=self.colors["accent_red_hover"],
            activeforeground=self.colors["text_white"],
            relief="flat",
            cursor="hand2",
            state=tk.DISABLED,
            padx=10,
            pady=7,
            command=self._stop_camera
        )
        self.btn_stop.pack(fill=tk.X, pady=3)

        # 5. Enregistrer l'image
        self.btn_save = tk.Button(
            card,
            text="💾  Enregistrer l'image",
            font=btn_font,
            bg=self.colors["accent_amber"],
            fg=self.colors["text_white"],
            activebackground=self.colors["accent_amber_hover"],
            activeforeground=self.colors["text_white"],
            relief="flat",
            cursor="hand2",
            state=tk.DISABLED,
            padx=10,
            pady=7,
            command=self._save_image
        )
        self.btn_save.pack(fill=tk.X, pady=3)

        # Sélecteur du moteur de détection
        mode_box = tk.Frame(card, bg=self.colors["bg_card"])
        mode_box.pack(fill=tk.X, pady=(10, 0))

        tk.Label(
            mode_box,
            text="MOTEUR DE DÉTECTION",
            font=("Segoe UI", 8, "bold"),
            bg=self.colors["bg_card"],
            fg=self.colors["text_muted"]
        ).pack(anchor="w")

        modes = ["auto", "classique", "dnn"]
        self.combo_mode = ttk.Combobox(
            mode_box,
            values=modes,
            state="readonly",
            textvariable=self.detection_mode,
            font=("Segoe UI", 9)
        )
        self.combo_mode.pack(fill=tk.X, pady=(3, 2))

        # Si le modèle Deep Learning n'est pas installé, on informe clairement
        if not self.detector.dnn_available:
            hint = (
                "Modèle SSD absent : le mode 'auto' utilise Haar + HOG/SVM.\n"
                "Voir scripts/telecharger_modele_ssd.py"
            )
        else:
            hint = "Modèle SSD MobileNet V2 chargé et disponible."
        tk.Label(
            mode_box,
            text=hint,
            font=("Segoe UI", 7),
            bg=self.colors["bg_card"],
            fg=self.colors["text_muted"],
            justify="left",
            wraplength=260,
            anchor="w"
        ).pack(fill=tk.X)

    def _build_camera_status_card(self, parent):
        """Indicateur visuel et textuel du statut de la caméra."""
        card = self._make_card(parent, "📡 STATUT DE LA CAMÉRA")

        row = tk.Frame(card, bg=self.colors["bg_card"])
        row.pack(fill=tk.X, pady=2)

        # Pastille LED circulaire
        self.led_canvas = tk.Canvas(
            row, width=18, height=18,
            bg=self.colors["bg_card"], highlightthickness=0,
        )
        self.led_canvas.pack(side=tk.LEFT, padx=(0, 8))
        self.led_circle = self.led_canvas.create_oval(
            2, 2, 16, 16,
            fill=self.colors["accent_red"],
            outline=""
        )

        self.lbl_camera_status = tk.Label(
            row,
            text="Caméra désactivée",
            font=("Segoe UI", 9, "bold"),
            bg=self.colors["bg_card"],
            fg=self.colors["text_muted"]
        )
        self.lbl_camera_status.pack(side=tk.LEFT)

        self.lbl_camera_info = tk.Label(
            card,
            text="Périphérique : Webcam (Index 0) • 640×480",
            font=("Segoe UI", 8),
            bg=self.colors["bg_card"],
            fg=self.colors["text_muted"],
            anchor="w"
        )
        self.lbl_camera_info.pack(fill=tk.X, pady=(3, 0))

    def _build_model_info_card(self, parent):
        """Zone d'informations sur le modèle d'intelligence artificielle."""
        card = self._make_card(parent, "🧠 MODÈLE D'IA UTILISÉ")

        info = self.detector.get_model_info()

        def add_row(lbl, val):
            f = tk.Frame(card, bg=self.colors["bg_card"])
            f.pack(fill=tk.X, pady=2)
            tk.Label(
                f, text=lbl, font=("Segoe UI", 8, "bold"),
                bg=self.colors["bg_card"], fg=self.colors["text_muted"], width=11, anchor="w"
            ).pack(side=tk.LEFT)
            val_widget = tk.Label(
                f, text=val, font=("Segoe UI", 8),
                bg=self.colors["bg_card"], fg=self.colors["text_light"], anchor="w", justify="left"
            )
            val_widget.pack(side=tk.LEFT, fill=tk.X, expand=True)
            return val_widget

        add_row("Moteur :", info["name"])
        add_row("Mode :", info["mode_label"])
        add_row("Méthode :", info["architecture"])
        add_row("Backend :", info["backend"])
        add_row("Classes :", info["active_classes"])
        self.lbl_inference_val = add_row("Inférence :", "En attente")

        tk.Label(
            card,
            text=(
                "Scores : probabilité DNN, score SVM brut, ou "
                "« Score non disponible » pour Haar."
            ),
            font=("Segoe UI", 7),
            bg=self.colors["bg_card"],
            fg=self.colors["text_muted"],
            justify="left",
            wraplength=260,
            anchor="w"
        ).pack(fill=tk.X, pady=(6, 0))

    def _build_viewport(self, parent):
        """Grande zone d'affichage pour les images et la vidéo."""
        card = tk.Frame(
            parent,
            bg=self.colors["bg_card"],
            highlightbackground=self.colors["border"],
            highlightthickness=1,
            padx=10,
            pady=8
        )
        card.pack(fill=tk.BOTH, expand=True, pady=(0, 10))

        # Barre supérieure du visualiseur
        top = tk.Frame(card, bg=self.colors["bg_card"])
        top.pack(fill=tk.X, pady=(0, 6))

        self.lbl_viewport_title = tk.Label(
            top,
            text="📺 FLUX VIDÉO / VISUALISEUR",
            font=("Segoe UI", 10, "bold"),
            bg=self.colors["bg_card"],
            fg=self.colors["accent_cyan"]
        )
        self.lbl_viewport_title.pack(side=tk.LEFT)

        self.lbl_overlay_info = tk.Label(
            top,
            text="FPS : -- | Résolution : --",
            font=("Segoe UI", 9),
            bg=self.colors["bg_card"],
            fg=self.colors["text_muted"]
        )
        self.lbl_overlay_info.pack(side=tk.RIGHT)

        # Surface Canvas pour rendu haute performance
        self.canvas = tk.Canvas(
            card,
            bg=self.colors["bg_viewport"],
            highlightthickness=0,
            cursor="crosshair"
        )
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Configure>", self._on_resize)
        self._draw_placeholder()

    def _draw_placeholder(self):
        """Affiche un écran d'attente soigné avec mire de visée."""
        self.canvas.delete("all")
        w = self.canvas.winfo_width() or 640
        h = self.canvas.winfo_height() or 420

        cx, cy = w // 2, h // 2
        r = 50
        self.canvas.create_oval(
            cx - r, cy - r, cx + r, cy + r,
            outline=self.colors["border"],
            dash=(3, 3),
            width=2
        )
        self.canvas.create_line(cx - r - 20, cy, cx + r + 20, cy, fill=self.colors["border"])
        self.canvas.create_line(cx, cy - r - 20, cx, cy + r + 20, fill=self.colors["border"])

        self.canvas.create_text(
            cx, cy - 8,
            text="📷 FLUX VIDÉO OU IMAGE EN ATTENTE",
            font=("Segoe UI", 12, "bold"),
            fill=self.colors["text_light"]
        )
        self.canvas.create_text(
            cx, cy + 20,
            text="Ouvrez une image ou activez la caméra pour démarrer la détection d'objets",
            font=("Segoe UI", 9),
            fill=self.colors["text_muted"]
        )

    def _on_resize(self, event):
        """Redessine le canvas proprement lors du redimensionnement de la fenêtre."""
        if self.displayed_image is not None:
            self._render_image(self.displayed_image)
        elif not self.camera_active:
            self._draw_placeholder()

    def _build_results_card(self, parent):
        """Panneau d'affichage des objets détectés et de leurs scores."""
        card = tk.Frame(
            parent,
            bg=self.colors["bg_card"],
            highlightbackground=self.colors["border"],
            highlightthickness=1,
            padx=12,
            pady=8,
            height=210
        )
        card.pack(fill=tk.X)
        card.pack_propagate(False)

        top = tk.Frame(card, bg=self.colors["bg_card"])
        top.pack(fill=tk.X, pady=(0, 6))

        tk.Label(
            top,
            text="📊 RÉSULTATS DES DÉTECTIONS RÉELLES",
            font=("Segoe UI", 10, "bold"),
            bg=self.colors["bg_card"],
            fg=self.colors["accent_cyan"]
        ).pack(side=tk.LEFT)

        # Compteur total de détections
        self.lbl_count_badge = tk.Label(
            top,
            text="0 Détection",
            font=("Segoe UI", 9, "bold"),
            bg=self.colors["bg_card_inner"],
            fg=self.colors["text_muted"],
            padx=10,
            pady=2
        )
        self.lbl_count_badge.pack(side=tk.RIGHT)

        # Tableau des objets détectés (Treeview)
        table_wrap = tk.Frame(card, bg=self.colors["bg_card"])
        table_wrap.pack(fill=tk.BOTH, expand=True)

        cols = ("id", "type", "confidence", "box", "status")
        self.tree = ttk.Treeview(
            table_wrap,
            columns=cols,
            show="headings",
            style="Detection.Treeview",
            selectmode="browse"
        )

        self.tree.heading("id", text="#")
        self.tree.heading("type", text="Objet Détecté")
        self.tree.heading("confidence", text="Score / Mesure")
        self.tree.heading("box", text="Boîte Délimitante (X, Y, L, H)")
        self.tree.heading("status", text="Type de score")

        self.tree.column("id", width=35, anchor="center")
        self.tree.column("type", width=140, anchor="w")
        self.tree.column("confidence", width=130, anchor="center")
        self.tree.column("box", width=220, anchor="center")
        self.tree.column("status", width=110, anchor="center")

        scroll = ttk.Scrollbar(
            table_wrap,
            orient=tk.VERTICAL,
            command=self.tree.yview,
            style="Dark.Vertical.TScrollbar"
        )
        self.tree.configure(yscrollcommand=scroll.set)

        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)

    # =========================================================================
    # ACTIONS DES BOUTONS
    # =========================================================================

    def _open_image(self):
        """Bouton : Ouvrir une image."""
        if self.camera_active:
            self._stop_camera(restaurer_image=False)

        file_path = filedialog.askopenfilename(
            title="Sélectionner une image pour l'analyse",
            filetypes=[
                ("Images supportées", "*.jpg *.jpeg *.png *.bmp *.webp *.tiff"),
                ("Tous les fichiers", "*.*")
            ]
        )
        if not file_path:
            return

        img = cv2.imread(file_path)
        if img is None:
            messagebox.showerror("Erreur", f"Impossible d'ouvrir le fichier :\n{file_path}")
            return

        self.current_image = img
        self.displayed_image = img.copy()

        # Effectuer immédiatement l'analyse sur l'image
        self._analyze_image(self.current_image)

        # Mettre à jour l'état des boutons
        self.btn_detect.config(state=tk.NORMAL, text="🔍  Détecter les objets")
        self.btn_save.config(state=tk.NORMAL)
        self.lbl_viewport_title.config(text=f"🖼️ IMAGE : {Path(file_path).name}")
        h, w = img.shape[:2]
        self.lbl_overlay_info.config(text=f"Résolution : {w}×{h}")

    def _start_camera(self):
        """Bouton : Activer la caméra."""
        if self.camera_active:
            return

        self.camera = CameraThread(source=0, width=640, height=480)
        success = self.camera.start()
        if not success:
            self.camera = None
            messagebox.showerror(
                "Erreur Caméra",
                "Impossible d'ouvrir la caméra (Index 0).\n\n"
                "Vérifiez que votre webcam est connectée et n'est pas déjà utilisée "
                "par une autre application."
            )
            return

        self.camera_active = True
        self.continuous_detect = False
        self._live_annotated = None

        # Boutons
        self.btn_camera.config(state=tk.DISABLED)
        self.btn_stop.config(state=tk.NORMAL)
        self.btn_detect.config(state=tk.NORMAL, text="🔍  Détecter les objets")
        self.btn_save.config(state=tk.NORMAL)

        # Statut LED Vert
        self.led_canvas.itemconfig(self.led_circle, fill=self.colors["accent_green"])
        self.lbl_camera_status.config(
            text="Caméra active (En direct)",
            fg=self.colors["accent_green"],
        )
        self.lbl_viewport_title.config(text="📹 FLUX VIDÉO EN DIRECT (WEBCAM)")

    def _stop_camera(self, restaurer_image=True):
        """Bouton : Arrêter la caméra et libérer la ressource."""
        if not self.camera_active:
            return

        if self.camera is not None:
            self.camera.stop()
            self.camera = None

        self.camera_active = False
        self.continuous_detect = False
        self._live_annotated = None
        self.btn_detect.config(text="🔍  Détecter les objets", bg=self.colors["accent_purple"])

        # Boutons
        self.btn_camera.config(state=tk.NORMAL)
        self.btn_stop.config(state=tk.DISABLED)
        if self.current_image is None:
            self.btn_detect.config(state=tk.DISABLED)
            self.btn_save.config(state=tk.DISABLED)

        # Statut LED Rouge
        self.led_canvas.itemconfig(self.led_circle, fill=self.colors["accent_red"])
        self.lbl_camera_status.config(text="Caméra désactivée", fg=self.colors["text_muted"])
        self.lbl_overlay_info.config(text="FPS : 0.0 | Caméra arrêtée")
        self.lbl_viewport_title.config(text="📺 FLUX VIDÉO / VISUALISEUR")

        # Revenir à l'image statique précédente (si demandé)
        if restaurer_image and self.current_image is not None:
            self._analyze_image(self.current_image)
        elif self.current_image is None:
            self.displayed_image = None
            self._draw_placeholder()

    def _detect_objects(self):
        """Bouton : Détecter les objets."""
        if self.camera_active:
            # Sur flux vidéo en direct : bascule la détection en continu
            self.continuous_detect = not self.continuous_detect
            if self.continuous_detect:
                self.btn_detect.config(
                    text="⚡ Détection Active (ON)",
                    bg=self.colors["accent_green"]
                )
            else:
                self._live_annotated = None
                self.btn_detect.config(
                    text="🔍  Détecter les objets",
                    bg=self.colors["accent_purple"]
                )
        elif self.current_image is not None:
            # Sur image fixe
            self._analyze_image(self.current_image)

    def _save_image(self):
        """Bouton : Enregistrer l'image analysée."""
        target = self.displayed_image if self.displayed_image is not None else self.current_image
        if target is None:
            messagebox.showinfo("Information", "Aucune image ou capture à enregistrer.")
            return

        file_path = filedialog.asksaveasfilename(
            title="Enregistrer l'image analysée",
            defaultextension=".png",
            filetypes=[
                ("Image PNG", "*.png"),
                ("Image JPEG", "*.jpg"),
                ("Tous les fichiers", "*.*")
            ],
            initialfile=f"robotvision_{int(time.time())}.png"
        )
        if not file_path:
            return

        try:
            ok = cv2.imwrite(file_path, target)
        except Exception:
            ok = False
            logger.exception("Échec de l'écriture de l'image")
        if ok:
            messagebox.showinfo("Succès", f"Image enregistrée avec succès :\n{file_path}")
        else:
            messagebox.showerror(
                "Erreur",
                "Échec lors de l'enregistrement de l'image.\n"
                "Vérifiez le dossier de destination et les droits d'écriture.",
            )

    # =========================================================================
    # BOUCLE MULTITHREADÉE ET DÉTECTION NON-BLOQUANTE
    # =========================================================================

    def _analyze_image(self, bgr_img):
        """Exécute la détection réelle sur une image statique."""
        try:
            annotated, detections, elapsed_ms = self.detector.detect(
                bgr_img, mode=self.detection_mode.get()
            )
        except RuntimeError as exc:
            messagebox.showerror("Modèle indisponible", str(exc))
            return
        except Exception as exc:
            logger.exception("Erreur pendant l'analyse d'une image")
            messagebox.showerror(
                "Erreur d'analyse",
                f"Impossible d'analyser cette image :\n{exc}",
            )
            return

        self._live_annotated = None
        self.displayed_image = annotated
        self.latest_detections = detections
        self.inference_time_ms = elapsed_ms

        self._render_image(self.displayed_image)
        self._update_results(detections, elapsed_ms)

    def _video_refresh_loop(self):
        """Rafraîchit la vidéo sans jamais bloquer l'interface."""
        try:
            # Les résultats du thread d'inférence sont consommés ici, dans le
            # thread Tkinter : aucun appel Tk n'est fait depuis un worker.
            self._process_detection_results()

            if (
                self.camera_active
                and self.camera is not None
                and not self.camera.is_running()
            ):
                logger.warning("La caméra s'est arrêtée de façon inattendue.")
                self._stop_camera()

            if self.camera_active and self.camera is not None:
                frame = self.camera.get_frame()
                if frame is not None:
                    fps = self.camera.get_fps()
                    w, h = self.camera.get_resolution()
                    self.lbl_overlay_info.config(text=f"FPS : {fps:.1f} | Résolution : {w}×{h}")

                    if self.continuous_detect:
                        # Détection en tâche de fond pour ne pas figer le flux vidéo
                        if not self.is_detecting:
                            self.is_detecting = True
                            threading.Thread(
                                target=self._async_detect_task,
                                args=(frame.copy(), self.detection_mode.get()),
                                daemon=True
                            ).start()

                        image = self._live_annotated if self._live_annotated is not None else frame
                        self.displayed_image = image
                        self._render_image(image)
                    else:
                        # Rendu direct du flux webcam
                        self._live_annotated = None
                        self.displayed_image = frame
                        self._render_image(frame)

        except Exception:
            logger.exception("Erreur dans la boucle vidéo")

        # Prochain appel dans ~30 ms (~30 FPS)
        self.root.after(30, self._video_refresh_loop)

    def _async_detect_task(self, frame, mode):
        """Worker thread pour exécuter le modèle d'IA sans ralentir l'affichage."""
        try:
            annotated, detections, elapsed_ms = self.detector.detect(frame, mode=mode)
            self._detection_queue.put(("ok", annotated, detections, elapsed_ms))
        except RuntimeError as exc:
            # Modèle DNN demandé mais absent : l'interface revient au mode auto
            self._detection_queue.put(("model_error", str(exc)))
        except Exception as exc:
            logger.exception("Erreur de détection asynchrone")
            self._detection_queue.put(("error", str(exc)))
        finally:
            self.is_detecting = False

    def _process_detection_results(self):
        """Applique les résultats du worker, uniquement depuis le thread Tkinter."""
        while True:
            try:
                result = self._detection_queue.get_nowait()
            except queue.Empty:
                return

            # Ignorer les résultats obsolètes si la caméra/le mode a changé.
            if not (self.camera_active and self.continuous_detect):
                continue

            kind = result[0]
            if kind == "ok":
                _, annotated, detections, elapsed_ms = result
                self._live_annotated = annotated
                self.displayed_image = annotated
                self.latest_detections = detections
                self.inference_time_ms = elapsed_ms
                self._update_results(detections, elapsed_ms)
            elif kind == "model_error":
                self.continuous_detect = False
                self._live_annotated = None
                self.btn_detect.config(
                    text="🔍  Détecter les objets",
                    bg=self.colors["accent_purple"],
                )
                messagebox.showerror("Modèle indisponible", result[1])
                return
            else:
                self.continuous_detect = False
                self._live_annotated = None
                self.btn_detect.config(
                    text="🔍  Détecter les objets",
                    bg=self.colors["accent_purple"],
                )
                messagebox.showerror(
                    "Erreur de détection",
                    f"La détection continue a été arrêtée :\n{result[1]}",
                )
                return

    def _render_image(self, bgr_image):
        """Redimensionne et affiche l'image sur le Canvas en conservant le ratio."""
        if bgr_image is None or bgr_image.size == 0:
            return

        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        if cw < 40 or ch < 40:
            return

        ih, iw = bgr_image.shape[:2]
        scale = min(cw / iw, ch / ih)
        nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))

        # Conversion BGR -> RGB et redimensionnement avec Pillow
        rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb).resize((nw, nh), Image.Resampling.BILINEAR)
        self._photo_cache = ImageTk.PhotoImage(pil_img)

        self.canvas.delete("all")
        px = (cw - nw) // 2
        py = (ch - nh) // 2
        self.canvas.create_image(px, py, anchor="nw", image=self._photo_cache)

    def _update_results(self, detections, elapsed_ms):
        """Met à jour le tableau avec les détections RÉELLES retournées par le modèle."""
        # 1. Badge total détections
        count = len(detections)
        if count > 0:
            self.lbl_count_badge.config(
                text=f"{count} Détection{'s' if count > 1 else ''}",
                bg="#065f46",
                fg="#a7f3d0"
            )
        else:
            self.lbl_count_badge.config(
                text="0 Détection",
                bg=self.colors["bg_card_inner"],
                fg=self.colors["text_muted"]
            )

        # 2. Temps d'inférence
        self.lbl_inference_val.config(text=f"{elapsed_ms:.1f} ms")

        # 3. Lignes du tableau
        for item in self.tree.get_children():
            self.tree.delete(item)

        if not detections:
            self.tree.insert(
                "", tk.END,
                values=("-", "Aucun objet détecté", "--", "--", "En veille"),
            )
            return

        for det in detections:
            x, y, w, h = det["box"]
            box_text = f"X:{x}, Y:{y} ({w}×{h} px)"
            score_text = det.get("score_text", "Score non disponible")
            kind = det.get("score_kind")
            if kind == "probability":
                stat = "Probabilité du réseau"
            elif kind == "svm_score":
                stat = "Score SVM (brut)"
            else:
                stat = "Score non disponible"

            self.tree.insert(
                "",
                tk.END,
                values=(
                    det["id"],
                    f"🎯 {det['type']}",
                    score_text,
                    box_text,
                    stat
                )
            )

    def _on_closing(self):
        """Ferme la caméra et détruit la fenêtre."""
        self.continuous_detect = False
        self.camera_active = False
        if self.camera is not None:
            self.camera.stop()
            self.camera = None
        self.root.destroy()


def main():
    """Lancement de l'application."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s : %(message)s",
    )
    root = tk.Tk()
    root.robotvision_app = RobotVisionAI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
