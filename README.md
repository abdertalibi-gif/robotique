# RobotVision AI

Application pédagogique de **vision par ordinateur** : détection d'objets sur une
image, une vidéo locale ou un flux caméra, avec seuil de confiance, exports,
comparaison original/annoté et statistiques, dans une interface web moderne
(FastAPI). Une interface de bureau alternative (Tkinter) est également fournie.

Projet réalisé dans le cadre de l'exposé :
**« TensorFlow, Keras, Google Colab et OpenCV — Applications en intelligence
artificielle et en robotique »**.

---

## 1. Présentation

RobotVision AI montre comment un système robotique peut « voir » son environnement :

```
Caméra ou image  →  OpenCV (prétraitement)  →  Modèle de détection  →  Résultats  →  Interface
```

Deux modes de détection sont proposés :

| Mode | Modèle | Scores affichés |
|------|--------|-----------------|
| **Classique OpenCV** (toujours disponible) | Haar Cascades (visages, yeux) + HOG/SVM (personnes) | Haar : « Score non disponible » ; HOG : score SVM brut |
| **Deep Learning** (optionnel) | SSD MobileNet V2 entraîné sur COCO (80 classes), exécuté avec `cv2.dnn` | Probabilité softmax réelle (0 à 100 %) |

Le mode `auto` utilise le Deep Learning **si le modèle est installé**, sinon il
bascule automatiquement sur le mode classique. Le mode réellement utilisé est
toujours affiché dans l'interface.

> **Honnêteté des scores** : aucun pourcentage n'est inventé. Haar Cascades ne
> fournit pas de score calibré ; HOG/SVM fournit une valeur de décision brute
> (ce n'est pas une probabilité). Seul le réseau SSD produit une probabilité.

### Aperçu de l'interface

**Mode Deep Learning (SSD MobileNet V2) :**

![Interface RobotVision AI en mode Deep Learning](docs/images/interface_dnn.jpg)

**Mode classique OpenCV (Haar Cascades), avec score honnêtement indisponible :**

![Interface RobotVision AI en mode classique](docs/images/interface_classique.jpg)

**Vidéo locale avec détection continue :**

![Détection sur une vidéo locale](docs/images/interface_video.jpg)

**Statistiques et historique des analyses :**

![Statistiques et historique](docs/images/interface_statistiques.jpg)

---

## 2. Fonctionnalités

- Ouvrir une image depuis l'ordinateur (JPEG, PNG, BMP, WEBP).
- Ouvrir une **vidéo locale** (MP4/WebM/OGG) et détecter frame par frame.
- Activer / arrêter la caméra (via `getUserMedia()` du navigateur).
- Détecter les objets sur une image fixe, une vidéo ou une frame caméra.
- Détection continue sur la caméra ou la vidéo (~2 analyses/seconde, non bloquante).
- **Seuil de confiance réglable** (5 à 95 %), appliqué au modèle DNN.
- Affichage des boîtes, du nom des classes et des scores disponibles.
- Compteur réel du nombre de détections et temps d'analyse.
- **Comparaison glissante original / image annotée** pour une image.
- **Exports PNG, JSON et CSV**, plus enregistrement serveur dans `results/`.
- **Statistiques** : analyses, détections cumulées, temps d'inférence moyen, FPS du flux.
- **Historique** des dernières analyses et graphique des détections.
- **Liste centralisée des modèles** avec statut réel (chargé / absent).
- Statut réel de la caméra, du mode et du modèle.
- Gestion explicite des erreurs (fichier invalide, caméra refusée, modèle absent).
- Interface responsive (ordinateur, tablette, mobile).
- Interface de bureau Tkinter conservée en alternative.

---

## 3. Architecture technique

```
RobotVisionAI/
├── app.py                       # POINT D'ENTRÉE PRINCIPAL (serveur web FastAPI)
├── detector.py                  # Moteur de détection (Haar, HOG, SSD/OpenCV DNN)
├── camera.py                    # Capture webcam pour l'interface de bureau
├── main.py                      # Interface de bureau Tkinter (alternative)
├── requirements.txt             # Dépendances Python
├── templates/
│   └── index.html               # Interface web
├── static/
│   ├── css/style.css            # Thème sombre bleu
│   └── js/app.js                # Interactions, caméra/vidéo, seuil, exports, stats
├── models/
│   ├── haarcascade_frontalface_default.xml
│   ├── haarcascade_eye.xml
│   └── dnn/                     # Modèle SSD optionnel (non versionné)
├── scripts/
│   └── telecharger_modele_ssd.py  # Installation MANUELLE du modèle Deep Learning
├── colab/
│   └── RobotVisionAI_Colab.ipynb  # Notebook TensorFlow/Keras/Colab
├── tests/
│   ├── test_detector.py         # Tests unitaires du moteur de détection
│   └── test_validation.py       # Tests validation des images et uploads
├── docs/
│   ├── PRESENTATION.md          # Scénario de démo + texte oral
│   └── RAPPORT_AUDIT.md         # Audit, corrections et résultats mesurés
└── results/                     # Images enregistrées (générées)
```

**Point d'entrée principal : `app.py`.** L'interface Tkinter (`main.py`) est une
alternative de bureau, utile si aucun navigateur n'est disponible.

### Rôle exact des technologies

| Technologie | Utilisation réelle dans ce projet |
|-------------|-----------------------------------|
| **OpenCV** | Lecture/écriture d'images, capture webcam, niveaux de gris, cascades Haar, HOG/SVM, exécution du réseau `cv2.dnn`, dessin des boîtes |
| **TensorFlow** | Le modèle SSD utilisé a été **entraîné** avec l'API TensorFlow Object Detection. TensorFlow n'est **pas requis à l'exécution** (OpenCV charge le graphe `.pb`). |
| **Keras** | Utilisé uniquement dans le notebook Colab pour construire/entraîner un classifieur de démonstration. **Non utilisé par l'application.** |
| **Google Colab** | Environnement proposé pour exécuter le notebook d'entraînement sans installation locale. |

Aucune de ces technologies n'est « simulée » : si TensorFlow/Keras ne sont pas
utilisés par le programme principal, c'est écrit clairement.

---

## 4. Prérequis (Windows)

- Windows 10 ou 11.
- **Python 3.10 ou supérieur** (testé avec Python 3.13).
- Une webcam (facultative pour le mode image).
- Un navigateur récent (Chrome, Edge ou Firefox).

Vérifier Python :

```powershell
python --version
```

---

## 5. Installation étape par étape

Ouvrir PowerShell **dans le dossier du projet** :

```powershell
cd "C:\chemin\vers\RobotVisionAI"

# 1. Créer l'environnement virtuel
python -m venv .venv

# 2. Activer l'environnement (PowerShell)
.venv\Scripts\Activate.ps1

# Si PowerShell bloque l'activation :
# Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

# 3. Installer les dépendances
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> En `cmd.exe`, l'activation est : `.venv\Scripts\activate.bat`

---

## 6. Lancement

### Application web (recommandée)

```powershell
.venv\Scripts\Activate.ps1
uvicorn app:app --reload
```

Ouvrir ensuite : **http://127.0.0.1:8000**

Pour autoriser l'accès depuis un autre appareil du réseau local :

```powershell
uvicorn app:app --host 0.0.0.0 --port 8000
```

### Application de bureau Tkinter (alternative)

```powershell
.venv\Scripts\Activate.ps1
python main.py
```

---

## 7. Modèle Deep Learning (optionnel)

### 7.1 Modèle utilisé

| Élément | Valeur |
|---------|--------|
| Nom | **SSD MobileNet V2 COCO** (`ssd_mobilenet_v2_coco_2018_03_29`) |
| Source officielle | TensorFlow Object Detection Model Zoo : `https://download.tensorflow.org/models/object_detection/ssd_mobilenet_v2_coco_2018_03_29.tar.gz` |
| Configuration OpenCV | `https://github.com/opencv/opencv_extra` → `testdata/dnn/ssd_mobilenet_v2_coco_2018_03_29.pbtxt` |
| Format | Graphe TensorFlow gelé (`.pb`) + configuration texte (`.pbtxt`) |
| Classes | 80 classes COCO (personne, voiture, chaise, bouteille, chien, etc.) |
| Dépendance d'exécution | **OpenCV uniquement** (`cv2.dnn`) |
| Taille installée | ≈ 70 Mo (`.pb`) + 116 Ko (`.pbtxt`) |

### 7.2 Installation manuelle

```powershell
python scripts/telecharger_modele_ssd.py
# ou sans confirmation :
python scripts/telecharger_modele_ssd.py --yes
```

Le script place les fichiers dans `models/dnn/` :

```
models/dnn/frozen_inference_graph.pb
models/dnn/ssd_mobilenet_v2_coco_2018_03_29.pbtxt
```

Empreintes SHA-256 relevées lors de l'installation de référence :

```
frozen_inference_graph.pb
2a8d8a89d695842e60d8c6d144181100555563e21acf2fa1e8f561fec5c3c6ad

ssd_mobilenet_v2_coco_2018_03_29.pbtxt
cfbecf9447c384403ef5cf695f4cd0bb4840c1312938280350639a9a8e82d303
```

Le script tente d'abord HTTPS et, si le certificat du site est refusé sur la
machine, bascule sur HTTP **uniquement parce que l'intégrité est vérifiée par
SHA-256**. Il extrait l'archive dans un dossier temporaire, contrôle les deux
empreintes, puis déplace les fichiers validés dans `models/dnn/`. Une archive
incomplète ou falsifiée est rejetée et aucun fichier existant n'est remplacé.

L'application **ne télécharge jamais** de modèle automatiquement. Sans ces
fichiers, elle fonctionne en mode classique et l'indique dans l'interface.

### 7.3 Vérifier que le modèle est reconnu

```powershell
python -c "from detector import ObjectDetector; d=ObjectDetector(); print(d.get_model_info()['mode_label'], d.dnn_available)"
```

Résultat attendu si le modèle est installé :

```
Deep Learning (SSD MobileNet V2 / COCO) True
```

---

## 8. Test avec une image

Des images d'exemple sont fournies dans `exemples/` :
`exemple_visage.jpg` (cascades Haar) et `exemple_personnes.png` (HOG et SSD).

1. Lancer l'application web.
2. Cliquer sur **Image** (bouton « Ouvrir une image locale ») et choisir une photo.
3. Choisir le moteur : `Automatique`, `Classique OpenCV` ou `Deep Learning`.
4. Régler éventuellement le **seuil de confiance** (actif en mode DNN).
5. Cliquer sur **Détecter**.
6. Lire les résultats à droite : classe, score disponible, boîte, temps d'analyse.
7. Cocher **Comparer original / annoté** et déplacer le curseur pour comparer.
8. Exporter avec **PNG annoté**, **JSON** ou **CSV**, ou cliquer sur **Enregistrer**
   pour télécharger l'image, puis **Serveur** pour l'écrire dans `results/`.

### Seuil de confiance

Le curseur va de 5 % à 95 % et n'agit que sur les probabilités du modèle DNN.
Il est automatiquement désactivé en mode classique, car Haar et HOG/SVM ne
produisent pas de probabilité calibrée. Le seuil réellement appliqué est indiqué
dans la réponse de l'API et dans le panneau « Détails ».

### Exports et statistiques

- **PNG annoté** : dernière image analysée avec les boîtes dessinées.
- **JSON** : mode, modèle, seuil, temps, résolution et toutes les détections.
- **CSV** : une ligne par détection (`id, classe, score, type_score, boîte`).
- Le panneau **Statistiques & historique** conserve les 30 dernières analyses
  (8 affichées), calcule la moyenne d'inférence et trace un graphique.
- Le **FPS du flux** est mesuré dans le navigateur avec
  `requestVideoFrameCallback` ; il mesure la fluidité de la source, pas la
  vitesse du modèle.

Test en ligne de commande (sans interface) :

```powershell
python -c "import cv2; from detector import ObjectDetector; d=ObjectDetector(); img=cv2.imread('mon_image.jpg'); a,dets,ms=d.detect(img,'auto'); print(d.last_mode, len(dets), ms); [print(x['type'], x['score_text']) for x in dets]"
```

---

## 9. Test avec une caméra ou une vidéo

### Caméra

1. Cliquer sur **Caméra** et autoriser l'accès dans le navigateur.
2. Cliquer sur **Détecter** pour analyser une frame.
3. Ou activer **Détection continue** pour un rafraîchissement automatique.
4. Les boîtes sont dessinées au-dessus de la vidéo sans bloquer le flux.
5. Cliquer sur **Arrêter** pour libérer le périphérique.

Si la caméra est refusée ou occupée, un message explicite s'affiche.

### Vidéo locale

1. Cliquer sur **Vidéo** et choisir un fichier MP4 (H.264), WebM ou OGG.
2. La lecture démarre en boucle ; le FPS de la source s'affiche dans l'aperçu.
3. Cliquer sur **Détecter** ou activer **Détection continue**.
4. Utiliser **Arrêter** pour revenir à l'image précédemment chargée, le cas échéant.

La lecture dépend des codecs supportés par le navigateur. En cas d'échec, essayer
un MP4 H.264 ou un WebM VP8/VP9 ; le message d'erreur reste explicite.

---

## 10. API HTTP

| Endpoint | Méthode | Description |
|----------|---------|-------------|
| `/` | GET | Interface web |
| `/api/detect` | POST | Détection ; champs `file` (image), `mode` (`auto`, `classique`, `dnn`) et `confidence` (0 à 1, défaut 0,5) |
| `/api/save` | POST | Enregistre une image dans `results/` et renvoie une URL (jamais un chemin local) |
| `/api/model-info` | GET | État réel des modèles et politique de scores |
| `/api/health` | GET | État du serveur, mode et disponibilité DNN |
| `/results/<fichier>` | GET | Image enregistrée |
| `/docs` | GET | Documentation interactive FastAPI |

Exemple avec `curl` :

```powershell
curl.exe -X POST http://127.0.0.1:8000/api/detect -F "file=@mon_image.jpg" -F "mode=auto" -F "confidence=0.6"
```

Le champ `confidence` est validé entre 0 et 1 ; `threshold_applied` indique dans
la réponse si le seuil a réellement été utilisé (uniquement en mode DNN).

### Robustesse et sécurité

- Upload limité à **10 Mo** et à **40 mégapixels** ; les dimensions sont
  contrôlées depuis l'en-tête de l'image avant tout décodage complet.
- Types MIME autorisés : JPEG, PNG, BMP et WEBP. Un fichier vide, corrompu ou
  de dimensions excessives est rejeté avec une erreur HTTP explicite.
- L'orientation EXIF est appliquée après validation des dimensions.
- Les noms de fichiers enregistrés sont générés aléatoirement dans `results/` ;
  aucun chemin local n'est renvoyé par l'API.
- CORS est restreint aux origines locales `http://localhost:<port>` et
  `http://127.0.0.1:<port>` (HTTP ou HTTPS) ; les autres origines ne reçoivent
  pas d'en-tête `Access-Control-Allow-Origin`.
- Un verrou protège l'inférence DNN partagée entre requêtes concurrentes.

---

## 11. Comprendre les scores

| Détecteur | Valeur affichée | Signification |
|-----------|-----------------|---------------|
| SSD MobileNet V2 | `87.3 %` | Probabilité softmax réelle du réseau |
| HOG/SVM | `Score SVM +0.84` | Sortie brute de la fonction de décision SVM (pas une probabilité) |
| Haar Cascades | `Score non disponible` | OpenCV ne fournit aucun score calibré pour ces cascades |

Le nombre affiché est toujours le **nombre réel de détections** retournées après
suppression des doublons (NMS / IoU).

---

## 12. Détection classique vs Deep Learning

| Critère | OpenCV classique (Haar + HOG) | Deep Learning (SSD MobileNet) |
|---------|-------------------------------|-------------------------------|
| Principe | Caractéristiques codées à la main (contrastes, gradients) | Réseau de neurones entraîné sur des milliers d'images |
| Classes | Visages, yeux, personnes (et voitures si cascade fournie) | 80 classes COCO |
| Score | Aucun score calibré (Haar) / score SVM (HOG) | Probabilité réelle |
| Vitesse | Très rapide sur CPU | Rapide sur CPU (~0,15 à 0,5 s par image) |
| Robustesse | Sensible à la lumière, à la pose, aux occultations | Meilleure robustesse, mais erreurs possibles |
| Installation | Immédiate (modèles fournis) | Modèle à télécharger (~70 Mo) |
| Entraînement | Non (détecteurs pré-câblés) | Oui, avec TensorFlow/Keras (voir Colab) |

---

## 13. Dépannage

### Le port 8000 est déjà utilisé

```powershell
uvicorn app:app --port 8001
```

### `ModuleNotFoundError: fastapi` (ou `cv2`)

L'environnement virtuel n'est pas activé ou les dépendances manquent :

```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### PowerShell refuse d'activer l'environnement

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

### La caméra ne s'ouvre pas dans le navigateur

- Autoriser la caméra dans les paramètres du site.
- Fermer Teams/Zoom/OBS qui utilisent déjà la caméra.
- Utiliser `http://127.0.0.1:8000` (et non une adresse IP distante en HTTP).
- Vérifier les paramètres de confidentialité Windows (Caméra).

### « Modèle Deep Learning non installé »

C'est normal si le modèle n'a pas été téléchargé. Lancer :

```powershell
python scripts/telecharger_modele_ssd.py
```

### Aucune détection en mode classique

- Améliorer l'éclairage et se placer face à la caméra.
- Les cascades Haar ne détectent que des visages/yeux de face.
- Utiliser le mode Deep Learning pour des objets variés.

### Erreur `cv2.dnn.readNetFromTensorflow`

- Vérifier que les deux fichiers `.pb` et `.pbtxt` sont présents dans `models/dnn/`.
- Relancer `python scripts/telecharger_modele_ssd.py`.

### L'interface Tkinter ne s'ouvre pas

- Tkinter est inclus avec Python sous Windows ; réinstaller Python en cochant
  « tcl/tk and IDLE » si nécessaire.

---

## 14. Limites connues

- **Pas de suivi d'objets** entre deux frames (pas de tracking) : chaque analyse est indépendante.
- **Pas de commande de robot** : le programme ne pilote aucun actionneur ; il illustre
  uniquement la perception visuelle.
- Les cascades Haar sont sensibles à la lumière et aux visages de profil.
- Le modèle SSD COCO est limité aux 80 classes de son entraînement.
- Les scores Haar ne sont pas disponibles ; HOG/SVM n'est pas une probabilité.
- Le seuil de confiance ne s'applique qu'au modèle DNN ; il est désactivé pour
  Haar et HOG/SVM.
- La lecture vidéo dépend des codecs du navigateur (MP4 H.264, WebM VP8/VP9).
- Les exports et l'historique sont stockés côté navigateur ; l'historique est
  perdu au rechargement de la page.
- La détection continue analyse environ 2 images/seconde (limite volontaire pour
  préserver la fluidité et le CPU).
- Le notebook Colab entraîne un **classifieur** de démonstration, pas un détecteur
  de boîtes ; il sert à expliquer Keras, pas à remplacer SSD.

---

## 15. Démonstration universitaire

Le scénario détaillé (**5 à 10 minutes**, avec une variante courte et des
approfondissements) et le texte oral sont dans
**[docs/PRESENTATION.md](docs/PRESENTATION.md)**.

Résumé du parcours :

1. Présenter l'interface et le mode actif.
2. Charger une image, lancer la détection.
3. Expliquer les scores et le nombre de détections.
4. Activer **Caméra**, montrer la détection continue.
5. Relier le pipeline à OpenCV, TensorFlow/Keras et Colab.
6. Citer une application robotique (contrôle qualité, robot mobile), sans prétendre
   que le programme commande un robot.

---

## 16. Tests réalisés

Tests effectués sur la machine de développement Windows (Python 3.13.14,
OpenCV 5.0.0, FastAPI 0.149.0, Starlette 1.9.0, Edge headless) :

### 16.1 Tests automatisés fournis (18/18 réussis)

```powershell
python -m unittest discover -s tests -v
```

- `tests/test_detector.py` (9 tests) : modèles classiques chargés, visage + yeux,
  scores jamais présentés comme des probabilités, seuil DNN, bascule `auto`,
  erreur explicite si le DNN manque, NMS avec scores SVM négatifs.
- `tests/test_validation.py` (9 tests) : MIME, fichier vide, fichier corrompu,
  limite de taille sans lecture complète, limite 40 mégapixels avant décodage,
  orientation EXIF, normalisation des modes.
- `py_compile` sur tous les modules : OK.
- `node --check static/js/app.js` : OK (si Node.js est installé).

### 16.2 Tests d'intégration et de bout en bout

**API et détecteurs**

- `GET /` : HTTP 200 ; `/api/health` : version `3.0.0` ; `/api/model-info` :
  5 modèles décrits.
- Détection sur `exemples/exemple_personnes.png` (640 × 480) :
  SSD → 2 personnes (98,4 % et 61,3 %) à seuil 50 % ; **1 personne à 98,4 %**
  à seuil 90 % ; HOG → 1 personne.
- `exemple_visage.jpg` : Haar → 1 visage et 2 yeux ; SSD → 1 personne (91,1 %).
- Modes `classique`, `dnn` et `auto` : HTTP 200 avec le champ `mode` cohérent
  avec le moteur réellement utilisé.
- Seuil hors limites, MIME invalide, mode inconnu, image corrompue et image
  30000 × 30000 → erreurs HTTP explicites (400 ou 413 selon le cas).
- `POST /api/save` : fichier écrit dans `results/`, URL relative renvoyée,
  aucun chemin local exposé.
- 12 requêtes de détection simultanées : 12 réponses valides.
- CORS : origine `http://localhost:3000` acceptée ; origine externe sans
  `Access-Control-Allow-Origin` ; préflight local autorisant `GET, POST`.

**Interface web (Edge headless, CDP)**

- Image DNN : 2 détections à 50 %, 1 détection à 90 % ; mode classique : 1 HOG.
- Comparaison original/annoté : rectangles strictement identiques
  (`482,388,586,440`), curseur et `clip-path` fonctionnels.
- Exports téléchargés et contrôlés : PNG 405 265 octets, JSON 964 octets,
  CSV 164 octets.
- Caméra factice : activation, 2 analyses continues, overlay 586 × 440,
  arrêt propre.
- Vidéo WebM VP8 : décodage 640 × 480, 2 analyses continues, retour à l'image
  précédente et arrêt propre.
- Aucune exception JavaScript ni erreur console pendant le parcours.

**Applications de bureau**

- Interface Tkinter construite et utilisée en modes `classique` et `dnn`.
- Webcam réelle ouverte avec OpenCV (`480 × 640 × 3`), environ 27 FPS,
  détection continue et arrêt propre.

**Archive livrée, extraite sans modèle DNN**

- 18 tests : 16 réussis, 2 ignorés explicitement (tests DNN).
- `GET /` → 200 ; `/api/health` → mode `classique`, 3 modèles, DNN absent.
- Détection classique → 1 personne ; API `dnn` → HTTP 400 explicite.

### 16.3 Non testé

- Le notebook n'a pas été exécuté dans Google Colab (JSON et cellules vérifiés
  localement).
- Les navigateurs Firefox et Safari, ainsi qu'une webcam physique dans le
  navigateur, ne sont pas couverts par les tests automatisés.
- Le test vidéo utilise un WebM VP8 ; un MP4 H.264 dépend des codecs du
  navigateur.
- Aucun test de charge au-delà de 12 requêtes simultanées.

> Les tests automatisés n'ajoutent aucune dépendance : `unittest` fait partie de
> la bibliothèque standard Python. Les tests navigateur ont utilisé Edge en mode
> headless via le protocole CDP, sans Selenium.

---

## 17. Nettoyage et archive

L'archive finale doit exclure :

- `.venv/` (environnement virtuel) ;
- `__pycache__/` et fichiers `.pyc` ;
- les images générées dans `results/` ;
- le modèle volumineux `models/dnn/*.pb` et `*.pbtxt` (à réinstaller avec le script).

Un fichier `.gitignore` est fourni pour éviter ces éléments dans Git.

L'archive de remise est `RobotVisionAI_university.zip` (environ 0,9 Mo,
27 fichiers, sans modèle DNN, sans environnement virtuel et sans cache Python).
Le modèle SSD reste réinstallable avec
`python scripts/telecharger_modele_ssd.py`.

---

## 18. Licence

Projet pédagogique universitaire. Libre d'utilisation et de modification.
"# weary-shadow" 
