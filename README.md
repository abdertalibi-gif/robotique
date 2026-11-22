<div align="center">

<!-- Dark Navy / Deep Blue / Cyan Hero Header -->
<table>
  <tr>
    <td align="center" bgcolor="#0a1128" width="980">
      <br />
      <h1><code>&nbsp;ROBOTVISION AI&nbsp;</code></h1>
      <h3><strong>Computer Vision &amp; Deep Learning Object Detection</strong></h3>
      <p><em>Perception Visuelle Artificielle, OpenCV, Haar Cascades, SSD MobileNet V2 &amp; TensorFlow</em></p>
      <p>
        Application complète de vision par ordinateur temps réel combinant vision classique (Haar, HOG+SVM)
        et réseaux de neurones convolutionnels profonds (SSD MobileNet V2 sur 80 classes COCO),
        déployable via interface Web réactive (Express + TypeScript) avec API REST d'inférence haute performance.
      </p>
      <p>
        <img src="https://img.shields.io/badge/Repository-abdertalibi--gif%2Frobotique-0a1128?style=for-the-badge&logo=github&logoColor=06b6d4&labelColor=121d3a&color=0ea5e9" alt="Repository" />
        <img src="https://img.shields.io/badge/Runtime-Node.js%2022%20%2F%20TypeScript-0a1128?style=for-the-badge&logo=typescript&logoColor=38bdf8&labelColor=121d3a&color=2563eb" alt="Node.js 22 / TypeScript" />
        <img src="https://img.shields.io/badge/Server-Express%20REST%20API-0a1128?style=for-the-badge&logo=express&logoColor=06b6d4&labelColor=121d3a&color=0891b2" alt="Express REST API" />
        <img src="https://img.shields.io/badge/Vision-OpenCV%20%26%20Haar%20Cascades-0a1128?style=for-the-badge&logo=opencv&logoColor=38bdf8&labelColor=121d3a&color=1d4ed8" alt="OpenCV" />
        <img src="https://img.shields.io/badge/Deep%20Learning-SSD%20MobileNet%20V2%20(COCO)-0a1128?style=for-the-badge&logo=tensorflow&logoColor=38bdf8&labelColor=121d3a&color=0284c7" alt="SSD MobileNet V2" />
        <img src="https://img.shields.io/badge/Notebook-Google%20Colab-0a1128?style=for-the-badge&logo=googlecolab&logoColor=f59e0b&labelColor=121d3a&color=d97706" alt="Google Colab" />
      </p>
      <br />
    </td>
  </tr>
</table>

<p>
  <a href="#a-propos--about-robotvisionai">À Propos</a> •
  <a href="#chaine-de-perception">Chaîne de Perception</a> •
  <a href="#moteurs-de-detection-et-transparence-des-scores">Moteurs de Détection</a> •
  <a href="#architecture-technique">Architecture</a> •
  <a href="#entrainement-vs-inference--google-colab">Entraînement vs Inférence</a> •
  <a href="#interface-utilisateur">Interface Utilisateur</a> •
  <a href="#galerie-decrans--mesures">Galerie &amp; Mesures</a> •
  <a href="#technologies--outils">Technologies</a> •
  <a href="#installation--demarrage-rapide">Démarrage Rapide</a> •
  <a href="#structure-du-depot">Structure</a> •
  <a href="#perspectives--evolutions-futures">Perspectives</a> •
  <a href="#auteur--author">Auteur</a>
</p>

</div>

---

## Sommaire / Table of Contents

1. [À Propos / About RobotVisionAI](#a-propos--about-robotvisionai)
2. [Chaîne de Perception Visuelle](#chaine-de-perception)
3. [Moteurs de Détection et Transparence des Scores](#moteurs-de-detection-et-transparence-des-scores)
4. [Architecture Technique et Pipeline d'Analyse](#architecture-technique)
5. [Entraînement vs Inférence & Google Colab](#entrainement-vs-inference--google-colab)
6. [Fonctionnalités de l'Interface Utilisateur](#interface-utilisateur)
7. [Galerie d'Écrans & Mesures Expérimentales](#galerie-decrans--mesures)
8. [Technologies & Outils](#technologies--outils)
9. [Installation & Démarrage Rapide](#installation--demarrage-rapide)
10. [Structure du Dépôt](#structure-du-depot)
11. [Perspectives & Évolutions Futures](#perspectives--evolutions-futures)
12. [Auteur / Author](#auteur--author)

---

<a id="a-propos--about-robotvisionai"></a>
## À Propos / About RobotVisionAI

**RobotVisionAI (`v3.0.0`)** est une application complète et modulaire de vision par ordinateur développée dans le cadre du **Master 1 — Sciences des Données et Intelligence Artificielle (SDIA)** à l'**Université Moulay Ismaïl — Faculté des Sciences de Meknès, Maroc**.

Ce projet démontre comment concevoir une chaîne de perception visuelle artificielle robuste et rigoureuse pour l'analyse d'images, de vidéos et de flux caméra en temps réel. Il articule deux approches fondamentales de la vision artificielle :

1. **La Vision par Ordinateur Classique (Descripteurs & Cascades) :**
   - Détection faciale et oculaire basée sur les classifieurs en cascade de Haar (méthode de Viola-Jones).
   - Détection de piétons basée sur les histogrammes de gradients orientés (HOG) associés à un classifieur linéaire SVM (*Support Vector Machine*).
2. **L'Apprentissage Profond (Deep Learning End-to-End) :**
   - Inférence temps réel par réseau convolutionnel pré-entraîné **SSD MobileNet V2** (*Single Shot MultiBox Detector*) capable d'identifier et localiser **80 classes d'objets** du benchmark COCO (personnes, véhicules, animaux, objets de l'environnement).
3. **Formalisation des Connaissances (`rapport/`) :**
   - Intègre également le rapport académique complet en LaTeX/PDF sur les *Logiques de Description et Ontologies (Owlready2)* appliqué à la modélisation sémantique formelle (`rapport/main.pdf`).

---

<a id="chaine-de-perception"></a>
## Chaîne de Perception Visuelle

```text
  ┌─────────────────┐       ┌──────────────────────┐       ┌────────────────────────┐       ┌──────────────────┐
  │  Source Visuelle│       │   Prétraitement      │       │   Moteur d'Inférence   │       │   Restitution &  │
  │  Image / Vidéo /│ ───▶  │   Redimensionnement, │ ───▶  │   Haar / HOG+SVM /     │ ───▶  │   Bounding Boxes │
  │  Webcam Stream  │       │   Niveaux de gris,   │       │   SSD MobileNet V2     │       │   JSON / CSV /   │
  │  (getUserMedia) │       │   Égalisation hist.  │       │   (80 classes COCO)    │       │   Statistiques   │
  └─────────────────┘       └──────────────────────┘       └────────────────────────┘       └──────────────────┘
```

- **Perception vs Action :** Conformément au rapport d'audit technique (`docs/RAPPORT_AUDIT.md`), l'application se concentre rigoureusement sur la perception et la détection d'objets sans inventer d'ordres moteurs matériels non branchés.
- **Support Multi-Sources :** Traitement unifié d'images fixes locales (`PNG`, `JPEG`, `WebP`, `BMP`), de fichiers vidéo (`MP4`, `WebM`, `OGG`) et du flux direct de la caméra via l'API HTML5 standard `navigator.mediaDevices.getUserMedia`.

---

<a id="moteurs-de-detection-et-transparence-des-scores"></a>
## Moteurs de Détection et Transparence des Scores

RobotVisionAI applique une politique stricte d'**honnêteté scientifique** dans l'affichage des métriques : aucun pourcentage de confiance n'est simulé lorsque le modèle sous-jacent ne produit pas de probabilité étalonnée.

| Détecteur | Famille | Cibles Détectées | Nature du Score (`score_kind`) | Affichage dans l'Interface | Seuil Réglable ? |
|:----------|:--------|:-----------------|:------------------------------:|:--------------------------:|:----------------:|
| **Haar Cascade Frontal Face** | Vision Classique | `Visage` (1 classe) | `null` | `Score non disponible` (`n/d`) | ❌ Non |
| **Haar Cascade Eyes** | Vision Classique | `Œil` (recherche dans ROI visage) | `null` | `Score non disponible` (`n/d`) | ❌ Non |
| **HOG + SVM People** | Vision Classique | `Personne` (1 classe) | `svm_score` | `Score SVM +1.73` (score de décision brut) | ❌ Non |
| **SSD MobileNet V2 (COCO)** | Deep Learning | **80 classes COCO** (traduites en français) | `probability` | `98.4 %` (probabilité softmax réelle) | ✅ Oui (`5 %` à `95 %`) |
| **YOLO (ONNX)** | Deep Learning | *Non installé* | — | *Affiché explicitement comme absent* | — |

> **Suppression Non-Maximale (NMS) personnalisée :** `detector.ts` intègre un algorithme NMS indépendant du signe (`iou_threshold = 0.4`), ce qui permet de traiter les scores de décision SVM négatifs sans les éliminer arbitrairement.

---

<a id="architecture-technique"></a>
## Architecture Technique et Pipeline d'Analyse

Le backend Node.js / TypeScript (`server.ts`) expose une API REST haute performance alimentée par le moteur modulaire `detector.ts` :

```mermaid
flowchart TB
    subgraph Client["Navigateur / Interface Web (Port 3000)"]
        UI["Tableau de bord 3 colonnes (templates/index.html)"]
        JS["Contrôleur d'état (static/js/app.js)"]
        Canvas["Overlay Canvas temps réel & Comparateur original/annoté"]
    end

    subgraph Server["Serveur Backend (server.ts - Express & TypeScript)"]
        API["Routes HTTP : /api/detect, /api/save, /api/model-info, /api/health"]
        Upload["Validation Sécurité : Multer mémoire, max 10 Mo, sonde 40 Mpx, EXIF"]
        Static["Distribution des assets statiques : /static & /results"]
    end

    subgraph Core["Moteur de Vision (detector.ts)"]
        Engine["ObjectDetector Facade"]
        Haar["Interpréteur Haar Cascades (XML OpenCV)"]
        SSD["TensorFlow.js COCO-SSD (MobileNet V2)"]
        Annot["Composition graphique SVG / Sharp (Boîtes, labels, mire)"]
    end

    UI -->|Image / Vidéo Frame| API
    API --> Upload --> Engine
    Engine --> Haar
    Engine --> SSD
    Engine --> Annot
    Annot -->|Base64 PNG + Détections JSON| JS
    JS --> Canvas
```

<div align="center">
  <img src="rapport_assets/fig_architecture.png" alt="Architecture en couches de RobotVisionAI" width="85%" />
  <p><em>Figure 1 : Architecture en couches détaillée du système RobotVisionAI (rapport_assets/fig_architecture.png)</em></p>
</div>

<div align="center">
  <img src="rapport_assets/fig_classes.png" alt="Diagramme de classes du système" width="85%" />
  <p><em>Figure 2 : Diagramme de classes extrait du code source (rapport_assets/fig_classes.png)</em></p>
</div>

---

<a id="entrainement-vs-inference--google-colab"></a>
## Entraînement vs Inférence & Google Colab

Le projet illustre le découplage standard de l'ingénierie IA :

- **Phase d'Entraînement (Hors ligne / Cloud) :** Illustrée dans [`colab/RobotVisionAI_Colab.ipynb`](colab/RobotVisionAI_Colab.ipynb) avec TensorFlow et Keras sur GPU Google Colab. Un apprentissage par transfert (*Transfer Learning*) est réalisé sur la base MobileNetV2 pour classifier des données d'exemple avec sauvegarde au format `.keras`.
- **Phase d'Inférence (Temps Réel / Production) :** Réalisée sans dépendance d'entraînement lourde au runtime, grâce à l'exécution directe du modèle SSD MobileNet V2 gelé.

---

<a id="interface-utilisateur"></a>
## Fonctionnalités de l'Interface Utilisateur

- **Aperçu et Comparateur Visuel :** Bascule *Original / Annoté* avec curseur glissant (*split-slider*) basé sur `clip-path` pour comparer les pixels source avec les détections.
- **Détection Continue :** Traitement automatique à cadence régulée (~2 analyses par seconde) pour préserver le CPU tout en conservant une fluidité d'affichage optimale sur flux vidéo ou webcam.
- **Exportations Multi-Formats :**
  - Image annotée en haute résolution (`PNG`).
  - Rapport structuré avec boîtes englobantes et scores étalonnés (`JSON`).
  - Tableau tabulaire prêt pour l'analyse de données (`CSV`).
- **Télémétrie & Statistiques :** Compteur total d'analyses, cumul des détections, calcul du temps moyen d'inférence en millisecondes, FPS réel du flux vidéo et histogramme dynamique des 12 dernières inférences dessiné sur `<canvas>`.

---

<a id="galerie-decrans--mesures"></a>
## Galerie d'Écrans & Mesures Expérimentales

### Détection Classique (Haar) vs Deep Learning (SSD MobileNet V2)

| Mode Classique OpenCV (Haar Cascades) | Mode Deep Learning (SSD MobileNet V2) |
| :---: | :---: |
| <img src="docs/images/interface_classique.jpg" alt="Interface mode classique" width="100%" /> | <img src="docs/images/interface_dnn.jpg" alt="Interface mode DNN" width="100%" /> |
| *Détection d'un visage et des yeux sur `exemple_visage.jpg`* | *Détection de 2 personnes avec probabilités (98.4 % et 61.3 %)* |

### Détection sur Flux Vidéo Continu & Statistiques de Performance

| Détection Vidéo en Continu | Panneau Statistiques & Historique |
| :---: | :---: |
| <img src="docs/images/interface_video.jpg" alt="Détection vidéo continue" width="100%" /> | <img src="docs/images/interface_statistiques.jpg" alt="Statistiques et historique" width="100%" /> |
| *Overlay dynamique des boîtes sur flux vidéo WebM en boucle* | *Moyenne d'inférence, FPS, historique et graphique à barres* |

### Métriques d'Inférence Mesurées & Couverture de Validation

| Temps d'Inférence SSD MobileNet V2 (10 exécutions, 640×480) | Couverture des Tests et Vérifications Statiques |
| :---: | :---: |
| <img src="rapport_assets/fig_perf.png" alt="Temps d'inférence mesurés" width="100%" /> | <img src="rapport_assets/fig_tests.png" alt="Vérifications automatisées" width="100%" /> |

---

<a id="technologies--outils"></a>
## Technologies & Outils

| Catégorie | Technologies et Bibliothèques Vérifiées |
|:----------|:----------------------------------------|
| **Langages de Programmation** | TypeScript (ES2022), JavaScript (ES6+ `"use strict"`), HTML5, CSS3, Python (Colab & scripts), LaTeX |
| **Backend & Serveur Web** | Node.js 22, Express (`^5.3.0`), Multer (`^2.5.0`), Sharp (`^0.35.5`), TSX (`^4.23.15`) |
| **Vision par Ordinateur** | `@techstark/opencv-js`, Haar Cascades XML (Viola-Jones), Sharp image processing, Canvas 2D API |
| **Intelligence Artificielle** | TensorFlow.js (`@tensorflow/tfjs ^4.22.0`), `@tensorflow-models/coco-ssd (^2.2.3)`, Google Colab |
| **Frontend & Interface** | Jinja2/HTML5 structuré, CSS Thème Dark Navy (`#0a1128`, `#121d3a`, `#06b6d4`), WebRTC `getUserMedia` |
| **Contrôle & Qualité** | TypeScript Compiler (`tsc --noEmit`), Linters statiques, Audit exhaustif (`docs/RAPPORT_AUDIT.md`) |

---

<a id="installation--demarrage-rapide"></a>
## Installation & Démarrage Rapide

### Prérequis
- **Node.js** version 20 ou supérieure (recommandé : Node.js 22 LTS).
- **npm** (inclus avec Node.js).
- Un navigateur web moderne compatible WebRTC et Canvas (Chrome, Edge, Firefox, Safari).

### 1. Cloner le Dépôt

```bash
git clone https://github.com/abdertalibi-gif/robotique.git
cd robotique
```

### 2. Installer les Dépendances

```bash
npm install
```

### 3. Lancer l'Application en Mode Développement

```bash
npm run dev
```

L'application démarre immédiatement sur :
👉 **`http://localhost:3000`** (ou `http://127.0.0.1:3000`)

### 4. Scripts npm Disponibles

| Commande | Rôle |
|:---------|:-----|
| `npm run dev` | Démarre le serveur de développement avec rechargement à chaud (`tsx watch server.ts` sur le port 3000) |
| `npm run build` | Compile les fichiers TypeScript vers le dossier `dist/` (`tsc`) |
| `npm run start` | Lance le serveur compilé de production (`node dist/server.js`) |
| `npm run lint` | Valide l'intégrité des types et de la syntaxe TypeScript sans émission (`tsc --noEmit`) |

---

<a id="structure-du-depot"></a>
## Structure du Dépôt

```text
robotique/
├── README.md                              # Documentation principale du dépôt (RobotVision AI)
├── package.json                           # Dépendances Node.js et scripts npm
├── tsconfig.json                          # Configuration du compilateur TypeScript
├── server.ts                              # Serveur Express & API REST (port 3000)
├── detector.ts                            # Moteur de détection (Haar Cascades + SSD MobileNet V2)
│
├── templates/
│   └── index.html                         # Tableau de bord web interactif (3 colonnes)
├── static/
│   ├── css/
│   │   └── style.css                      # Thème Dark Navy professionnel et responsive
│   └── js/
│       └── app.js                         # Logique client (caméra, vidéo, overlay, exports, stats)
│
├── models/
│   ├── haarcascade_frontalface_default.xml # Cascade Haar pour la détection faciale
│   ├── haarcascade_eye.xml                # Cascade Haar pour la détection oculaire
│   └── dnn/
│       └── README.txt                     # Documentation du modèle Deep Learning SSD
│
├── colab/
│   └── RobotVisionAI_Colab.ipynb          # Notebook Google Colab (TensorFlow, Keras, OpenCV)
│
├── exemples/
│   ├── README.txt                         # Informations sur les images de test
│   ├── exemple_personnes.png              # Image test personnes (640 × 480)
│   └── exemple_visage.jpg                 # Image test visage / yeux (512 × 512)
│
├── docs/
│   ├── PRESENTATION.md                    # Guide de soutenance et script oral
│   ├── RAPPORT_AUDIT.md                   # Rapport d'audit technique et sécurité
│   └── images/
│       ├── interface_classique.jpg        # Capture : détection classique Haar
│       ├── interface_dnn.jpg              # Capture : détection Deep Learning SSD
│       ├── interface_statistiques.jpg     # Capture : panneau statistiques et métriques
│       └── interface_video.jpg            # Capture : détection temps réel sur vidéo
│
├── rapport_assets/
│   ├── fig_architecture.png               # Schéma de l'architecture en couches
│   ├── fig_classes.png                    # Diagramme de classes du système
│   ├── fig_perf.png                       # Graphique des temps d'inférence mesurés
│   └── fig_tests.png                      # Graphique des tests et contrôles automatisés
│
├── rapport/
│   ├── main.tex                           # Source LaTeX du rapport académique (Ontologies & DL)
│   └── main.pdf                           # Version PDF compilée du rapport académique
│
└── results/                               # Dossier de sauvegarde des images annotées
```

---

<a id="perspectives--evolutions-futures"></a>
## Perspectives & Évolutions Futures

1. **Suivi d'Objets Multi-Images (*Tracking*) :**
   - Intégration d'un filtre de Kalman et de l'algorithme SORT / ByteTrack pour attribuer des identifiants continus (`ID`) aux cibles mobiles entre les frames vidéo successives.
2. **Accélération Matérielle WebGL / WebGPU :**
   - Exploitation du backend WebGL ou WebGPU de TensorFlow.js pour réduire la latence d'inférence sous les 30 ms sur processeur graphique.
3. **Estimation de Poses et Points Clés (*Pose Estimation*) :**
   - Déploiement d'un modèle PoseNet ou MoveNet pour détecter l'orientation squelettique corporelle et les gestes des utilisateurs.
4. **Optimisation Embarquée (Export ONNX / TensorRT) :**
   - Conversion des graphes TensorFlow vers ONNX Runtime et quantification FP16/INT8 pour déploiement direct sur cartes accélératrices embarquées (Nvidia Jetson, Raspberry Pi AI Kit).

---

<a id="auteur--author"></a>
## Auteur / Author

<div align="center">

**Abderrahim Talibi**  
*Master 1 — Sciences des Données et Intelligence Artificielle (SDIA)*  
**Faculté des Sciences de Meknès — Université Moulay Ismaïl (Maroc)**  

[![GitHub](https://img.shields.io/badge/GitHub-abdertalibi--gif-0a1128?style=for-the-badge&logo=github&logoColor=06b6d4&labelColor=121d3a&color=0ea5e9)](https://github.com/abdertalibi-gif)

</div>

---

<div align="center">
  <sub>RobotVision AI • Université Moulay Ismaïl • Année Universitaire 2026 – 2027</sub>
</div>
