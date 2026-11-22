<div align="center">

<!-- Dark Navy / Deep Blue / Cyan Hero Header -->
<table>
  <tr>
    <td align="center" bgcolor="#0a1128" width="980">
      <br />
      <h1><code>&nbsp;ROBOTIQUE &amp; ARTIFICIAL INTELLIGENCE&nbsp;</code></h1>
      <h3><strong>ROBOTIQUE &amp; AI</strong></h3>
      <p><em>Robotics Simulation, Computer Vision &amp; Intelligent Autonomous Systems</em></p>
      <p>
        Projet universitaire et technique d'ingénierie combinant simulation robotique,
        vision par ordinateur temps réel, intelligence artificielle (Deep Learning) et systèmes autonomes.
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
  <a href="#a-propos--about-the-repository">À Propos</a> •
  <a href="#projets--projects-overview">Projets</a> •
  <a href="#project-01--simulation-dun-robot-mobile">Projet 01 (Robot Mobile)</a> •
  <a href="#project-02--robotvisionai">Projet 02 (RobotVisionAI)</a> •
  <a href="#architecture-technique">Architecture</a> •
  <a href="#technologies--outils">Technologies</a> •
  <a href="#installation--demarrage-rapide">Démarrage Rapide</a> •
  <a href="#structure-du-depot">Structure</a> •
  <a href="#auteur--author">Auteur</a>
</p>

</div>

---

## Sommaire / Table of Contents

1. [À Propos / About the Repository](#a-propos--about-the-repository)
2. [Projets / Projects Overview](#projets--projects-overview)
3. [Project 01 — Simulation d'un Robot Mobile (Mobile Robot Simulation)](#project-01--simulation-dun-robot-mobile)
   - [Contexte et Modélisation Cinématique](#contexte-et-modelisation-cinematique)
   - [Paramètres Physiques et Contraintes](#parametres-physiques-et-contraintes)
   - [Statut de Vérification dans le Dépôt](#statut-de-verification-dans-le-depot)
4. [Project 02 — RobotVisionAI (`v3.0.0`)](#project-02--robotvisionai)
   - [Objectifs et Chaîne de Perception](#objectifs-et-chaine-de-perception)
   - [Moteurs de Détection et Transparence des Scores](#moteurs-de-detection-et-transparence-des-scores)
   - [Architecture Technique et Pipeline d'Analyse](#architecture-technique)
   - [Entraînement vs Inférence & Google Colab](#entrainement-vs-inference--google-colab)
   - [Fonctionnalités de l'Interface Utilisateur](#fonctionnalites-de-linterface-utilisateur)
   - [Galerie d'Écrans & Mesures](#galerie-decrans--mesures)
5. [Technologies & Outils](#technologies--outils)
6. [Installation & Démarrage Rapide](#installation--demarrage-rapide)
7. [Structure du Dépôt](#structure-du-depot)
8. [Perspectives & Évolutions Futures](#perspectives--evolutions-futures)
9. [Auteur / Author](#auteur--author)

---

<a id="a-propos--about-the-repository"></a>
## À Propos / About the Repository

Le dépôt **`abdertalibi-gif/robotique`** rassemble les travaux de recherche, de modélisation et de développement réalisés dans le cadre du **Master 1 — Sciences des Données et Intelligence Artificielle (SDIA)** à l'**Université Moulay Ismaïl — Faculté des Sciences de Meknès, Maroc**.

Ce projet s'articule autour de deux axes fondamentaux de la robotique autonome moderne :

1. **Modélisation et Navigation Robotique (Projet 01) :** Simulation scientifique d'un robot mobile à roues différentielles, intégrant la cinématique directe/inverse et le contrôle sous contraintes physiques.
2. **Perception Visuelle et Intelligence Artificielle (Projet 02 — `RobotVisionAI`) :** Application complète de vision par ordinateur en temps réel combinant vision classique (Haar Cascades) et réseaux de neurones profonds (**SSD MobileNet V2 / COCO 80 classes**), déployable via interface Web réactive (FastAPI / Express + TypeScript) et bureau.
3. **Formalisation des Connaissances (`rapport/`) :** Contient également le rapport académique complet en LaTeX/PDF sur les *Logiques de Description et Ontologies (Owlready2)* appliqué à la représentation formelle du monde robotique (`rapport/main.pdf`).

---

<a id="projets--projects-overview"></a>
## Projets / Projects Overview

| # | Projet | Discipline | Statut dans le Dépôt | Pile Technologique | Point d'Entrée |
|:-:|:-------|:-----------|:--------------------:|:-------------------|:---------------|
| **01** | **Simulation d'un Robot Mobile** | Robotique Mobile & Cinématique Différentielle | ⚠️ *Spécifié scientifiquement / code en cours d'intégration* | Python, Modélisation Numérique, Kinematics | Section 3 |
| **02** | **RobotVisionAI (`v3.0.0`)** | Vision par Ordinateur & Détection d'Objets IA | ✅ **Complet, Testé & Fonctionnel** | Node.js 22, TypeScript, Express, OpenCV WASM, TensorFlow.js, HTML5/CSS3 Canvas | `npm run dev` (Port 3000) |

---

<a id="project-01--simulation-dun-robot-mobile"></a>
## Project 01 — Simulation d'un Robot Mobile

<a id="contexte-et-modelisation-cinematique"></a>
### Contexte et Modélisation Cinématique

Le **Projet 01** s'intéresse à la modélisation cinématique, à la navigation odométrique et à la simulation trajectorielle d'un **robot mobile à deux roues motrices indépendantes** (entraînement différentiel) avec roulette folle (*caster wheel*) pour la stabilité.

#### Cinématique Différentielle

Soit un repère global $(O, \vec{X}, \vec{Y})$ et la posture du robot définie par le vecteur d'état :
$$X(t) = \begin{bmatrix} x(t) \\ y(t) \\ \theta(t) \end{bmatrix}$$

Pour un robot différentiel d'entraxe $D$ avec des roues de rayon $R_r$, les vitesses linéaires $v(t)$ et angulaires $\omega(t)$ s'expriment à partir des vitesses de rotation des roues gauche $\omega_g$ et droite $\omega_d$ :
$$v(t) = R_r \cdot \frac{\omega_d(t) + \omega_g(t)}{2}, \qquad \omega(t) = R_r \cdot \frac{\omega_d(t) - \omega_g(t)}{D}$$

Le modèle cinématique direct discret (intégration d'Euler à pas de temps $\Delta t$) s'écrit :
$$\begin{cases}
x(t + \Delta t) = x(t) + v(t) \cdot \cos\left(\theta(t) + \frac{\omega(t) \cdot \Delta t}{2}\right) \cdot \Delta t \\
y(t + \Delta t) = y(t) + v(t) \cdot \sin\left(\theta(t) + \frac{\omega(t) \cdot \Delta t}{2}\right) \cdot \Delta t \\
\theta(t + \Delta t) = \theta(t) + \omega(t) \cdot \Delta t
\end{cases}$$

<a id="parametres-physiques-et-contraintes"></a>
### Paramètres Physiques et Contraintes

Les paramètres théoriques cibles de dimensionnement pour le robot mobile sont les suivants :

| Paramètre | Symbole | Valeur Théorique | Unité | Description Physique |
|:----------|:-------:|:----------------:|:-----:|:---------------------|
| **Pas d'échantillonnage temporel** | $\Delta t$ | `0.1` | $\text{s}$ | Intervalle d'intégration discrète de l'odométrie |
| **Entraxe des roues** | $D$ | `0.05` | $\text{m}$ | Distance entre les points de contact des deux roues |
| **Rayon des roues motrices** | $R_r$ | `0.05` | $\text{m}$ | Rayon nominal des roues motrices gauche et droite |
| **Rayon de la roulette folle** | $R_0$ | `0.02` | $\text{m}$ | Rayon de la roue d'appui omnidirectionnelle |
| **Vitesse angulaire maximale** | $\omega_{0\text{Max}}$ | `10.0` | $\text{rad/s}$ | Saturation maximale de la vitesse de consigne des moteurs |
| **Accélération angulaire maximale** | $\Delta\omega_{0\text{Max}}$ | `2.0` | $\text{rad/s}^2$ | Limitation d'accélération pour éviter le patinage |

<a id="statut-de-verification-dans-le-depot"></a>
### Statut de Vérification dans le Dépôt

> **Audit de traçabilité :** Dans l'instantané actuel du dépôt Git, les fichiers sources du simulateur de robot mobile font l'objet d'un module en cours de finalisation et d'intégration. La brique de vision **RobotVisionAI** est conçue pour constituer le module de **perception environnementale** en amont de la boucle de commande de ce robot.

---

<a id="project-02--robotvisionai"></a>
## Project 02 — RobotVisionAI

**RobotVisionAI (`v3.0.0`)** est une application complète et modulaire de vision par ordinateur démontrant comment un système intelligent acquiert, traite et interprète son flux sensoriel visuel.

<a id="objectifs-et-chaine-de-perception"></a>
### Objectifs et Chaîne de Perception

```text
  ┌─────────────────┐       ┌──────────────────────┐       ┌────────────────────────┐       ┌──────────────────┐
  │  Source Visuelle│       │   Prétraitement      │       │   Moteur d'Inférence   │       │   Restitution &  │
  │  Image / Vidéo /│ ───▶  │   Redimensionnement, │ ───▶  │   Haar / HOG+SVM /     │ ───▶  │   Bounding Boxes │
  │  Webcam Stream  │       │   Niveaux de gris,   │       │   SSD MobileNet V2     │       │   JSON / CSV /   │
  │  (getUserMedia) │       │   Égalisation hist.  │       │   (80 classes COCO)    │       │   Statistiques   │
  └─────────────────┘       └──────────────────────┘       └────────────────────────┘       └──────────────────┘
```

- **Perception vs Action :** Conformément au rapport d'audit (`docs/RAPPORT_AUDIT.md`), l'application se concentre rigoureusement sur la perception et la détection d'objets sans inventer d'ordres moteurs matériels.
- **Support multi-source :** Traite des images fixes locales (`PNG`, `JPEG`, `WebP`, `BMP`), des fichiers vidéo (`MP4`, `WebM`, `OGG`) et le flux direct de la caméra via l'API standard `navigator.mediaDevices.getUserMedia`.

<a id="moteurs-de-detection-et-transparence-des-scores"></a>
### Moteurs de Détection et Transparence des Scores

RobotVisionAI applique une politique stricte d'**honnêteté scientifique** dans l'affichage des mesures : aucun pourcentage de confiance n'est simulé lorsque le modèle sous-jacent ne produit pas de probabilité étalonnée.

| Détecteur | Famille | Cibles Détectées | Nature du Score (`score_kind`) | Affichage dans l'Interface | Seuil Réglable ? |
|:----------|:--------|:-----------------|:------------------------------:|:--------------------------:|:----------------:|
| **Haar Cascade Frontal Face** | Vision Classique | `Visage` (1 classe) | `null` | `Score non disponible` (`n/d`) | ❌ Non |
| **Haar Cascade Eyes** | Vision Classique | `Œil` (recherche dans ROI visage) | `null` | `Score non disponible` (`n/d`) | ❌ Non |
| **HOG + SVM People** | Vision Classique | `Personne` (1 classe) | `svm_score` | `Score SVM +1.73` (score de décision brut) | ❌ Non |
| **SSD MobileNet V2 (COCO)** | Deep Learning | **80 classes COCO** (traduites en français) | `probability` | `98.4 %` (probabilité softmax réelle) | ✅ Oui (`5 %` à `95 %`) |
| **YOLO (ONNX)** | Deep Learning | *Non installé* | — | *Affiché explicitement comme absent* | — |

> **Suppression Non-Maximale (NMS) personnalisée :** `detector.ts` intègre une NMS indépendante du signe (`iou_threshold = 0.4`), ce qui permet de traiter les scores SVM négatifs sans les éliminer arbitrairement.

---

<a id="architecture-technique"></a>
### Architecture Technique et Pipeline d'Analyse

Le backend Node.js / TypeScript (`server.ts`) expose une API REST haute performance alimentée par le moteur `detector.ts` :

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
### Entraînement vs Inférence & Google Colab

Le projet illustre le découplage standard de l'ingénierie IA :

- **Phase d'Entraînement (Hors ligne / Cloud) :** Illustrée dans [`colab/RobotVisionAI_Colab.ipynb`](colab/RobotVisionAI_Colab.ipynb) avec TensorFlow et Keras sur GPU Google Colab. Un apprentissage par transfert (*Transfer Learning*) est réalisé sur la base MobileNetV2 pour classifier des données d'exemple avec sauvegarde au format `.keras`.
- **Phase d'Inférence (Temps Réel / Embarqué) :** Réalisée sans dépendance d'entraînement lourde au runtime, grâce à l'exécution directe du modèle SSD MobileNet V2 gelé.

---

<a id="fonctionnalites-de-linterface-utilisateur"></a>
### Fonctionnalités de l'Interface Utilisateur

- **Aperçu et Comparateur Visuel :** Bascule *Original / Annoté* avec curseur glissant (*split-slider*) basé sur `clip-path` pour comparer les pixels source avec les détections.
- **Détection Continue :** Traitement automatique à cadence régulée (~2 analyses par seconde) pour préserver le CPU tout en conservant une fluidité d'affichage optimale sur flux vidéo ou webcam.
- **Exportations Multi-Formats :**
  - Image annotée en haute résolution (`PNG`).
  - Rapport structuré avec boîtes et scores étalonnés (`JSON`).
  - Tableau tabulaire prêt pour l'analyse de données (`CSV`).
- **Télémétrie & Statistiques :** Compteur total d'analyses, cumul des détections, calcul du temps moyen d'inférence en millisecondes, FPS réel du flux vidéo et histogramme dynamique des 12 dernières inférences dessiné sur `<canvas>`.

---

<a id="galerie-decrans--mesures"></a>
### Galerie d'Écrans & Mesures

#### Détection Classique (Haar) vs Deep Learning (SSD MobileNet V2)

| Mode Classique OpenCV (Haar Cascades) | Mode Deep Learning (SSD MobileNet V2) |
| :---: | :---: |
| <img src="docs/images/interface_classique.jpg" alt="Interface mode classique" width="100%" /> | <img src="docs/images/interface_dnn.jpg" alt="Interface mode DNN" width="100%" /> |
| *Détection d'un visage et des yeux sur `exemple_visage.jpg`* | *Détection de 2 personnes avec probabilités (98.4 % et 61.3 %)* |

#### Détection sur Flux Vidéo Continu & Statistiques de Performance

| Détection Vidéo en Continu | Panneau Statistiques & Historique |
| :---: | :---: |
| <img src="docs/images/interface_video.jpg" alt="Détection vidéo continue" width="100%" /> | <img src="docs/images/interface_statistiques.jpg" alt="Statistiques et historique" width="100%" /> |
| *Overlay dynamique des boîtes sur flux vidéo WebM en boucle* | *Moyenne d'inférence, FPS, historique et graphique à barres* |

#### Métriques d'Inférence Mesurées & Couverture de Validation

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
├── README.md                              # Documentation principale du dépôt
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

1. **Intégration Complète du Robot Mobile (Projet 01) :**
   - Implémentation du moteur de simulation 2D en TypeScript/Canvas ou Python avec affichage des trajectoires d'odométrie, des vitesses $v(t)$, $\omega(t)$ et des cônes de détection capteurs.
2. **Couplage Vision ↔ Navigation Robotique :**
   - Interfaçage des boîtes englobantes détectées par RobotVisionAI avec l'algorithme d'évitement d'obstacles du robot différentiel (*Vector Field Histogram* ou *Dynamic Window Approach*).
3. **Suivi d'Objets Multi-Images (*Tracking*) :**
   - Intégration d'un filtre de Kalman et de l'algorithme SORT / ByteTrack pour attribuer des identifiants continus aux cibles mobiles entre les frames vidéo.
4. **Accélération Matérielle WebGL / WebGPU :**
   - Exploitation du backend WebGL ou WebGPU de TensorFlow.js pour réduire la latence d'inférence en direct sous les 30 ms sur GPU standard.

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
  <sub>Robotique &amp; Artificial Intelligence • Université Moulay Ismaïl • Année Universitaire 2026 – 2027</sub>
</div>