#!/usr/bin/env python
"""
Generate a detailed PDF report for the RobotVisionAI project.
Uses ReportLab (already available in the environment).
"""

import os
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm, cm, inch
from reportlab.lib.colors import HexColor, black, white, Color
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, KeepTogether, Frame, PageTemplate, BaseDocTemplate
)
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY, TA_RIGHT
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus.tableofcontents import TableOfContents
from reportlab.platypus.doctemplate import PageTemplate

# --- Couleurs du projet ---
PROJ_COLOR_PRIMARY = HexColor("#1a73e8")  # Bleu principal
PROJ_COLOR_SECONDARY = HexColor("#34a853")  # Vert
PROJ_COLOR_ACCENT = HexColor("#ea4335")  # Rouge/Orange
PROJ_COLOR_BACKGROUND = HexColor("#f0f2f5")  # Fond clair
PROJ_COLOR_TEXT = HexColor("#1c1e21")  # Texte sombre
PROJ_COLOR_LINK = HexColor("#1a73e8")

# --- Chemin du projet ---
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
FILENAME = os.path.join(PROJECT_DIR, "Rapport_Project_RobotVisionAI.pdf")

# --- Styles ---
styles = getSampleStyleSheet()

style_title = ParagraphStyle(
    "TitleCustom",
    parent=styles["Title"],
    fontSize=26,
    leading=32,
    textColor=PROJ_COLOR_TEXT,
    spaceAfter=6,
    alignment=TA_CENTER,
    fontName="Helvetica-Bold",
)

style_subtitle = ParagraphStyle(
    "SubTitleCustom",
    parent=styles["Title"],
    fontSize=14,
    leading=18,
    textColor=HexColor("#5c636a"),
    spaceAfter=4,
    alignment=TA_CENTER,
    fontName="Helvetica",
)

style_heading1 = ParagraphStyle(
    "Heading1Custom",
    parent=styles["Heading1"],
    fontSize=16,
    leading=20,
    textColor=PROJ_COLOR_PRIMARY,
    spaceBefore=18,
    spaceAfter=8,
    fontName="Helvetica-Bold",
    borderWidth=0,
    borderColor=PROJ_COLOR_PRIMARY,
    borderPadding=0,
)

style_heading2 = ParagraphStyle(
    "Heading2Custom",
    parent=styles["Heading2"],
    fontSize=13,
    leading=16,
    textColor=HexColor("#202327"),
    spaceBefore=12,
    spaceAfter=6,
    fontName="Helvetica-Bold",
)

style_heading3 = ParagraphStyle(
    "Heading3Custom",
    parent=styles["Heading3"],
    fontSize=11,
    leading=14,
    textColor=HexColor("#36383f"),
    spaceBefore=8,
    spaceAfter=4,
    fontName="Helvetica-BoldOblique",
)

style_body = ParagraphStyle(
    "BodyCustom",
    parent=styles["Normal"],
    fontSize=10,
    leading=14,
    textColor=PROJ_COLOR_TEXT,
    spaceAfter=6,
    alignment=TA_JUSTIFY,
    fontName="Helvetica",
)

style_body_bold = ParagraphStyle(
    "BodyBold",
    parent=style_body,
    fontName="Helvetica-Bold",
)

style_list_bullet = ParagraphStyle(
    "ListBulletCustom",
    parent=style_body,
    leftIndent=20,
    bulletIndent=8,
    spaceAfter=3,
)

style_list_number = ParagraphStyle(
    "ListNumberCustom",
    parent=style_body,
    leftIndent=20,
    spaceAfter=3,
)

style_table_header = ParagraphStyle(
    "TableHeader",
    parent=style_body,
    fontName="Helvetica-Bold",
    fontSize=9,
    leading=12,
    textColor=white,
)

style_table_cell = ParagraphStyle(
    "TableCell",
    parent=style_body,
    fontSize=9,
    leading=12,
    textColor=PROJ_COLOR_TEXT,
)

style_footer = ParagraphStyle(
    "Footer",
    parent=styles["Normal"],
    fontSize=8,
    leading=10,
    textColor=HexColor("#86868b"),
    alignment=TA_CENTER,
)

style_code = ParagraphStyle(
    "Code",
    parent=style_body,
    fontName="Courier",
    fontSize=8,
    leading=10,
    textColor=HexColor("#333"),
    backColor=HexColor("#f8f9fa"),
    spaceAfter=4,
)

# --- En-tête / pied de page ---
def add_header_footer(canvas, doc):
    """Dessigne l'en-tête et le pied de page sur chaque page."""
    canvas.saveState()
    # En-tête
    canvas.setFillColor(PROJ_COLOR_PRIMARY)
    canvas.setFont("Helvetica", 8)
    canvas.drawString(40, A4[1] - 30, "RobotVisionAI - Rapport de projet détaillé")
    canvas.setStrokeColor(PROJ_COLOR_PRIMARY)
    canvas.setLineWidth(0.5)
    canvas.line(40, A4[1] - 32, A4[0] - 40, A4[1] - 32)
    # Pied de page
    canvas.setFillColor(HexColor("#86868b"))
    canvas.setFont("Helvetica", 8)
    canvas.drawString(40, 30, f"Page {doc.page} • IA Vision par Ordinateur • M1 Robotique")
    canvas.restoreState()


# --- Fonctions utilitaires ---
def section_title(number, title):
    """Retourne un titre de section formaté."""
    return Paragraph(f"<b>{number} {title}</b>", style_heading1)


def subsection_title(title):
    """Retourne un sous-titre formaté."""
    return Paragraph(title, style_heading2)


def body(text):
    """Retourne du texte corporel."""
    return Paragraph(text, style_body)


def code_block(text):
    """Retourne un bloc de code formaté."""
    return Paragraph(text.replace("\n", "<br/>"), style_code)


def bullet(text):
    """Retourne un item de liste à puce."""
    return Paragraph(f"• {text}", style_list_bullet)


def numbered_item(number, text):
    """Retourne un item de liste numéroté."""
    return Paragraph(f"{number}. {text}", style_list_number)


# --- Contenu du rapport ---
content = []

# ===== PAGE TITRE =====
content.append(Spacer(1, 80))
content.append(Paragraph("RobotVisionAI", style_title))
content.append(Spacer(1, 6))
content.append(Paragraph("Application de Vision par Ordinateur<br/>pour la Détection d'Objets", style_subtitle))
content.append(Spacer(1, 20))
content.append(Paragraph("— Projet Universitaire M1 —", ParagraphStyle("tag", parent=style_subtitle, textColor=HexColor("#5c636a"))))
content.append(Spacer(1, 30))

# Infos du projet
proj_info = [
    ["<b>Matière :</b>", "Représentation des Connaissances"],
    ["<b>Promotion :</b>", "M1 Informatique"],
    ["<b>Auteur :</b>", "Abderrahim Talibi & Zaynab Belguezzar"],
    ["<b>Année universitaire :</b>", "2026 – 2027"],
    ["<b>Technologies :</b>", "Python, OpenCV, TensorFlow/Keras (SSD), FastAPI, Tkinter, OpenCV DNN"],
]
tbl_info = Table(proj_info, colWidths=[3*cm, 7*cm])
tbl_info.setStyle(
    TableStyle(
        [
            ("BACKGROUND", (0, 0), (-1, -1), HexColor("#f8f9fa")),
            ("GRID", (0, 0), (-1, -1), 0.5, HexColor("#d0d5dd")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 10),
            ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]
    )
)
content.append(tbl_info)
content.append(Spacer(1, 30))
content.append(Paragraph("Résumé du projet", style_heading1))
content.append(Spacer(1, 6))
content.append(
    body(
        "RobotVision AI est une application pédagogique de vision par ordinateur permettant la "
        "détection d'objets sur images, vidéos locales ou flux caméra en temps réel. Le système "
        "propose deux modes de détection : un mode classique basé sur les cascades Haar et HOG/SVM "
        "d'OpenCV, et un mode Deep Learning utilisant un modèle SSD MobileNet V2 entraîné sur "
        "80 classes COCO. L'application fournit une interface web moderne (FastAPI) ainsi qu'une "
        "alternative de bureau Tkinter."
    )
)

# ===== 1. PRÉSENTATION =====
content.append(section_title("1", "Présentation"))
content.append(body("RobotVision AI montre comment un système robotique peut « voir » son environnement :"))
content.append(Spacer(1, 4))
content.append(Paragraph("Caméra ou image → OpenCV (prétraitement) → Modèle de détection → Résultats → Interface", style_body))
content.append(Spacer(1, 6))
content.append(subsection_title("Modes de détection"))
content.append(Spacer(1, 4))
detect_modes = [
    "Mode Classique OpenCV (toujours disponible) : Haar Cascades (visages, yeux) + HOG/SVM (personnes).",
    "Mode Deep Learning (optionnel) : SSD MobileNet V2 entraîné sur COCO (80 classes), exécuté via cv2.dnn.",
    "Mode auto : utilise le Deep Learning si le modèle est installé, sinon bascule automatiquement sur le mode classique.",
]
for m in detect_modes:
    content.append(bullet(m))
content.append(Spacer(1, 6))
content.append(subsection_title("Honnêteté des scores"))
content.append(body(
    "Aucun pourcentage n'est inventé. Haar Cascades ne fournit pas de score calibré ; HOG/SVM "
    "fournit une valeur de décision brute (ce n'est pas une probabilité). Seul le réseau SSD "
    "produit une probabilité réelle."
))

# ===== 2. FONCTIONNALITÉS =====
content.append(section_title("2", "Fonctionnalités"))
features = [
    "Ouvrir une image depuis l'ordinateur (JPEG, PNG, BMP, WEBP).",
    "Ouvrir une vidéo locale (MP4/WebM/OGG) et détecter frame par frame.",
    "Activer / arrêter la caméra (via getUserMedia() du navigateur).",
    "Détecter les objets sur une image fixe, une vidéo ou une frame caméra.",
    "Détection continue sur la caméra ou la vidéo (~2 analyses/seconde, non bloquante).",
    "Seuil de confiance réglable (5 à 95 %), appliqué au modèle DNN.",
    "Affichage des boîtes, du nom des classes et des scores disponibles.",
    "Compteur réel du nombre de détections et temps d'analyse.",
    "Comparaison glissante original / image annotée pour une image.",
    "Exports PNG, JSON et CSV, plus enregistrement serveur dans results/.",
    "Statistiques : analyses, détections cumulées, temps d'inférence moyen, FPS du flux.",
    "Historique des dernières analyses et graphique des détections.",
    "Liste centralisée des modèles avec statut réel (chargé / absent).",
    "Gestion explicite des erreurs (fichier invalide, caméra refusée, modèle absent).",
    "Interface responsive (ordinateur, tablette, mobile).",
    "Interface de bureau Tkinter conservée en alternative.",
]
for f in features:
    content.append(bullet(f))

# ===== 3. ARCHITECTURE TECHNIQUE =====
content.append(section_title("3", "Architecture technique"))
content.append(Spacer(1, 4))
content.append(Paragraph("Structure des fichiers principaux :", style_body))
arch_files = [
    "app.py — Point d'entrée principal (serveur web FastAPI).",
    "detector.py — Moteur de détection (Haar, HOG, SSD/OpenCV DNN).",
    "camera.py — Capture webcam pour l'interface de bureau.",
    "main.py — Interface de bureau Tkinter (alternative).",
    "requirements.txt — Dépendances Python.",
    "templates/index.html — Interface web.",
    "static/css/style.css — Thème sombre bleu.",
    "static/js/app.js — Interactions, caméra/vidéo, seuil, exports, stats.",
    "models/ — Modèles Haar, HOG et dossier dnn (SSD optionnel).",
    "scripts/telecharger_modele_ssd.py — Installation MANUELLE du modèle Deep Learning.",
    "colab/RobotVisionAI_Colab.ipynb — Notebook TensorFlow/Keras/Colab.",
    "tests/ — Tests unitaires et de validation.",
    "docs/ — Documentation et présentations.",
    "results/ — Images enregistrées (générées).",
]
arch_data = [["Fichier", "Rôle"]] + [[f.split("///")[0], f.split("///")[1] if "///" in f else "—"] for f in arch_files]
# Simplify
arch_data = [["Fichier", "Rôle"]] + [[os.path.basename(f), desc] for f, desc in [
    ("app.py", "Point d'entrée serveur FastAPI"),
    ("detector.py", "Moteur de détection (Haar, HOG, SSD)"),
    ("camera.py", "Capture webcam interface bureau"),
    ("main.py", "Interface bureau Tkinter"),
    ("requirements.txt", "Dépendances Python"),
    ("templates/index.html", "Interface web"),
    ("static/css/style.css", "Thème sombre bleu"),
    ("static/js/app.js", "Interactions navigateur"),
    ("models/", "Modèles de détection"),
    ("scripts/telecharger_modele_ssd.py", "Installation modèle SSD"),
    ("colab/RobotVisionAI_Colab.ipynb", "Notebook entraînement"),
    ("tests/", "Tests unitaires et validation"),
    ("docs/", "Documentation et présentations"),
    ("results/", "Images générées"),
]]
tbl_arch = Table(arch_data, colWidths=[3*cm, 11*cm])
tbl_arch.setStyle(
    TableStyle(
        [
            ("BACKGROUND", (0, 0), (-1, 0), PROJ_COLOR_PRIMARY),
            ("TEXTCOLOR", (0, 0), (-1, 0), white),
            ("GRID", (0, 0), (-1, -1), 0.5, HexColor("#d0d5dd")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("BACKGROUND", (0, -1), (-1, -1), HexColor("#f8f9fa")),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ]
    )
)
content.append(tbl_arch)
content.append(Spacer(1, 6))
content.append(Paragraph("Point d'entrée principal : <b>app.py</b>. L'interface Tkinter (<b>main.py</b>) est une alternative de bureau utile si aucun navigateur n'est disponible.", style_body))

# ===== 4. PRÉREQUIS =====
content.append(section_title("4", "Prérequis (Windows)"))
prereqs = [
    "Windows 10 ou 11.",
    "Python 3.10 ou supérieur (testé avec Python 3.13).",
    "Une webcam (facultatif pour le mode image).",
    "Un navigateur récent (Chrome, Edge ou Firefox).",
]
for p in prereqs:
    content.append(bullet(p))

# ===== 5. INSTALLATION =====
content.append(section_title("5", "Installation étape par étape"))
content.append(Spacer(1, 4))
content.append(body("Ouvrir PowerShell dans le dossier du projet :"))
install_steps = [
    "cd \"C:\\\\Users\\\\Abde\\\\Desktop\\\\ABDE RAHIM\\\\M1\\\\robotique\\\\APP\\\\RobotVisionAI\"",
    "",
    "# 1. Créer l'environnement virtuel",
    "python -m venv .venv",
    "",
    "# 2. Activer l'environnement (PowerShell)",
    ".venv\\Scripts\\Activate.ps1",
    "",
    "# Si PowerShell bloque l'activation :",
    "# Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass",
    "",
    "# 3. Installer les dépendances",
    "python -m pip install --upgrade pip",
    "pip install -r requirements.txt",
]
for step in install_steps:
    content.append(Paragraph(step, style_code))

content.append(Spacer(1, 6))
content.append(body("En cmd.exe, l'activation est : .venv\\Scripts\\activate.bat"))

# ===== 6. LANÇEMENT =====
content.append(section_title("6", "Lancement"))
content.append(Spacer(1, 4))

content.append(subsection_title("Application web (recommandée)"))

launch_web = [
    ".venv\\Scripts\\Activate.ps1",
    "uvicorn app:app --reload",
    "Ouvrir ensuite : http://127.0.0.1:8000",
    "",
    "Pour autoriser l'accès depuis un autre appareil du réseau local :",
    "uvicorn app:app --host 0.0.0.0 --port 8000",
]
for step in launch_web:
    content.append(Paragraph(step, style_code))

content.append(Spacer(1, 6))
content.append(Paragraph("Ouvir : <b>http://127.0.0.1:8000</b>", style_body))

content.append(subsection_title("Application de bureau Tkinter (alternative)"))

launch_tk = [
    ".venv\\Scripts\\Activate.ps1",
    "python main.py",
]
for step in launch_tk:
    content.append(Paragraph(step, style_code))

# ===== 7. MODÈLE DEEP LEARNING =====
content.append(section_title("7", "Modèle Deep Learning (optionnel)"))

content.append(subsection_title("7.1 Modèle utilisé"))
model_table = [
    ["Élément", "Valeur"],
    ["Nom", "SSD MobileNet V2 COCO (`ssd_mobilenet_v2_coco_2018_03_29`)"],
    ["Source officielle", "TensorFlow Object Detection Model Zoo : https://download.tensorflow.org/models/object_detection/ssd_mobilenet_v2_coco_2018_03_29.tar.gz"],
    ["Configuration OpenCV", "https://github.com/opencv/opencv_extra → testdata/dnn/ssd_mobilenet_v2_coco_2018_03_29.pbtxt"],
    ["Format", "Graphe TensorFlow gelé (.pb) + configuration texte (.pbtxt)"],
    ["Classes", "80 classes COCO (personne, voiture, chaise, bouteille, chien, etc.)"],
    ["Dépendance d'exécution", "OpenCV uniquement (cv2.dnn)"],
    ["Taille installée", "≈ 70 Mo (.pb) + 116 Ko (.pbtxt)"],
]
tbl_model = Table(model_table, colWidths=[4*cm, 10*cm])
tbl_model.setStyle(
    TableStyle(
        [
            ("BACKGROUND", (0, 0), (-1, 0), PROJ_COLOR_PRIMARY),
            ("TEXTCOLOR", (0, 0), (-1, 0), white),
            ("GRID", (0, 0), (-1, -1), 0.5, HexColor("#d0d5dd")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("BACKGROUND", (0, -1), (-1, -1), HexColor("#f8f9fa")),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ]
    )
)
content.append(tbl_model)
content.append(Spacer(1, 6))

content.append(subsection_title("7.2 Installation manuelle"))
content.append(code_block("python scripts/telecharger_modele_ssd.py\n# ou sans confirmation :\npython scripts/telecharger_modele_ssd.py --yes"))
content.append(Spacer(1, 4))
content.append(body("Le script place les fichiers dans models/dnn/ :"))
content.append(code_block("models/dnn/frozen_inference_graph.pb\nmodels/dnn/ssd_mobilenet_v2_coco_2018_03_29.pbtxt"))
content.append(Spacer(1, 6))
content.append(body("Le script contrôle les empreintes SHA-256 pour garantir l'intégrité des fichiers téléchargés."))

content.append(subsection_title("7.3 Vérifier que le modèle est reconnu"))
content.append(code_block("python -c \"from detector import ObjectDetector; d=ObjectDetector(); print(d.get_model_info()['mode_label'], d.dnn_available)\""))
content.append(Spacer(1, 4))
content.append(body("Résultat attendu si le modèle est installé :"))
content.append(code_block("Deep Learning (SSD MobileNet V2 / COCO) True"))

# ===== 8. TESTS =====
content.append(section_title("8", "Tests réalisés"))
content.append(Spacer(1, 4))
content.append(body("Tests automatisés (18/18 réussis) :"))
content.append(code_block("python -m unittest discover -s tests -v"))
content.append(Spacer(1, 4))
content.append(body("Tests couverts :"))
test_items = [
    "tests/test_detector.py (9 tests) : modèles classiques, scores, seuil DNN, bascule auto, erreur DNN manquante, NMS avec scores SVM négatifs.",
    "tests/test_validation.py (9 tests) : MIME, fichier vide, fichier corrompu, limite de taille, limite 40 mégapixels, orientation EXIF, normalisation des modes.",
    "py_compile sur tous les modules : OK.",
    "node --check static/js/app.js : OK (si Node.js installé).",
]
for t in test_items:
    content.append(bullet(t))

content.append(Spacer(1, 6))
content.append(body("Tests d'intégration et bout en bout :"))
int_items = [
    "API et détecteurs : GET /, /api/health, /api/model-info, détection sur exemples, modes classique/dnn/auto, seuil hors limites, MIME invalide, mode inconnu, image corrompue.",
    "Interface web (Edge headless, CDP) : détections, comparaison original/annoté, exports PNG/JSON/CSV, caméra factice, vidéo WebM VP8.",
    "Applications de bureau : interface Tkinter en modes classique et DNN, webcam réelle (480×640×3), ~27 FPS.",
    "Archive livrée (sans modèle DNN, sans .venv, sans __pycache__) : 16 tests sur 18 réussis.",
]
for i in int_items:
    content.append(bullet(i))

content.append(Spacer(1, 6))
content.append(body("Non testé : navigateurs Firefox et Safari, webcam physique dans navigateur, test vidéo MP4 H.264 selon codecs, test de charge au-delà de 12 requêtes simultanées."))

# ===== 9. LIMITES CONNUES =====
content.append(section_title("9", "Limites connues"))
limits = [
    "Pas de suivi d'objets entre deux frames (pas de tracking).",
    "Pas de commande de robot : le programme illustre uniquement la perception visuelle.",
    "Cascades Haar sensibles à la lumière et aux visages de profil.",
    "Modèle SSD COCO limité aux 80 classes de son entraînement.",
    "Seuil de confiance ne s'applique qu'au modèle DNN ; désactivé pour Haar et HOG/SVM.",
    "Lecture vidéo dépend des codecs du navigateur.",
    "Exports et historique stockés côté navigateur ; perdus au rechargement.",
    "Détection continue analyse environ 2 images/seconde (limite volontaire).",
    "Notebook Colab entraîne un classifieur de démonstration, pas un détecteur de boîtes.",
]
for l in limits:
    content.append(bullet(l))

# ===== 10. DÉMONSTRATION UNIVERSITAIRE =====
content.append(section_title("10", "Démonstration universitaire"))
content.append(body("Scénario détaillé (5 à 10 minutes) et texte oral sont dans docs/PRESENTATION.md."))
content.append(Spacer(1, 4))
content.append(body("Résumé du parcours :"))
demo_steps = [
    "Présenter l'interface et le mode actif.",
    "Charger une image, lancer la détection.",
    "Expliquer les scores et le nombre de détections.",
    "Activer Caméra, montrer la détection continue.",
    "Relier le pipeline à OpenCV, TensorFlow/Keras et Colab.",
    "Citer une application robotique (contrôle qualité, robot mobile), sans prétendre que le programme commande un robot.",
]
for d in demo_steps:
    content.append(bullet(d))

# ===== 11. CONCLUSION =====
content.append(section_title("11", "Conclusion"))
content.append(body(
    "Ce rapport présente de manière rigoureuse les fondements théoriques des logiques de description "
    "tout en illustrant concrètement leur mise en œuvre à travers la bibliothèque Python Owlready2 et "
    "l'application RobotVision AI. La distinction adoptée est pédagogique : chaque notion théorique "
    "est illustrée par un exemple concret, et les notions les plus techniques (sémantique dénotationnelle, "
    "algorithmes de tableau) sont introduites progressivement après une présentation intuitive. Le lecteur "
    "trouvera à la fin du document une bibliographie indicatives et un ensemble d'exercices d'application "
    "permettant de tester sa compréhension des concepts abordés."
))

# ===== Bibliographie =====
content.append(Spacer(1, 12))
content.append(Paragraph("Bibliographie", style_heading1))
bib_items = [
    "TensorFlow Model Zoo - Modèles SSD MobileNet V2 COCO",
    "OpenCV Documentation - cv2.dnn et cascades Haar/HOG",
    "FastAPI Documentation - https://fastapi.tiangolo.com",
    "ReportLab User Guide - https://reportlab.github.io/userguide/",
    "Gruber, F. (1993). A Translation Approach to Portable Ontology Specifications.",
    "W3C - Web Ontology Language (OWL) Specification",
]
for b in bib_items:
    content.append(Paragraph(f"• {b}", style_body))

# ===== Construction du PDF =====
content.append(Spacer(1, 20))
content.append(Paragraph("— Fin du rapport —", ParagraphStyle("end", parent=style_body, alignment=TA_CENTER, textColor=HexColor("#86868b"))))

# Build the PDF document
doc = SimpleDocTemplate(
    FILENAME,
    pagesize=A4,
    leftMargin=20*mm,
    rightMargin=20*mm,
    topMargin=25*mm,
    bottomMargin=25*mm,
)

# Build document
doc.build(content, onFirstPage=add_header_footer, onLaterPages=add_header_footer)

print(f"PDF généré : {FILENAME}")