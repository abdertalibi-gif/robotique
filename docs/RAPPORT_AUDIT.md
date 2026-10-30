# RobotVision AI — Rapport d'audit technique

**Date :** 22 octobre 2026  
**Version auditée :** 3.0.0  
**Périmètre :** application web FastAPI, interface Tkinter, moteur OpenCV,
frontend, notebook Colab, script de téléchargement du modèle, documentation.

---

## 1. Résumé exécutif

L'application a été auditée de bout en bout : lecture du code, recherche de
failles et d'incohérences, corrections, tests automatisés, tests réels de l'API,
tests navigateur headless, test de l'interface Tkinter et test de la webcam.

**État final :**

- **18 tests automatisés sur 18 réussis** (`unittest`).
- Détection réelle validée sur les deux images fournies, en modes classique,
  DNN et automatique.
- Interface web validée avec Edge headless : image, seuil, comparaison, exports,
  caméra factice, vidéo WebM, détection continue et arrêt.
- Interface Tkinter et webcam physique validées sur la machine d'audit.
- 12 requêtes API simultanées traitées sans erreur.
- CORS restreint aux origines locales et vérifié.
- Aucun résultat, score ou temps de test n'a été inventé dans ce rapport.

**Limites principales :** le notebook n'a pas été exécuté dans Google Colab, la
webcam physique n'a pas été testée dans le navigateur (seulement via OpenCV sur
le bureau), et les navigateurs Firefox/Safari ne sont pas couverts.

---

## 2. Environnement d'audit

| Élément | Valeur mesurée |
|---------|----------------|
| Système | Windows 10/11 |
| Python | 3.13.14 |
| Environnement | `.venv` externe au dossier livré |
| OpenCV | 5.0.0.93 |
| NumPy | 2.5.4 |
| FastAPI | 0.149.0 |
| Starlette | 1.9.0 |
| Navigateur | Microsoft Edge headless + CDP |
| Modèle DNN | SSD MobileNet V2 COCO 2018-03-29 |
| Modèles classiques | Haar visage, Haar yeux, HOG/SVM |

Le `.venv` situé dans le dossier du projet était incomplet (`cv2` absent). Tous
les tests ont donc utilisé l'environnement externe fonctionnel. Ce point est une
limite d'installation locale, pas une erreur du code.

---

## 3. Méthodologie

1. Audit statique de tous les modules Python, du JavaScript, du HTML/CSS, du
   notebook et des scripts.
2. Exécution des routes FastAPI avec images réelles, fichiers invalides, seuils
   limites, requêtes concurrentes et contrôles CORS.
3. Tests unitaires isolés du détecteur et de la validation des uploads.
4. Test de l'interface web dans Edge headless, piloté par le protocole CDP,
   avec un périphérique caméra factice.
5. Test de l'interface Tkinter, puis de la webcam réelle via OpenCV.
6. Contrôle des empreintes SHA-256 du modèle et du comportement du script
   d'installation.
7. Contrôle de compilation, de style et de syntaxe.

---

## 4. Corrections appliquées

### 4.1 Sécurité et robustesse de l'API

| Problème | Correction | Vérification |
|----------|------------|--------------|
| CORS ouvert avec credentials | Origines limitées à `localhost` et `127.0.0.1`, credentials désactivés | Origine locale acceptée ; origine externe sans en-tête CORS |
| Validation d'upload dispersée | Fonction unique `lire_upload()` pour `/api/detect` et `/api/save` | Tests MIME, vide, corrompu |
| Fichier entièrement lu avant contrôle de taille | Lecture plafonnée à 10 Mo + 1 octet | Test unitaire sans lecture complète |
| Images géantes décodées avant rejet | Contrôle des dimensions dans l'en-tête Pillow, limite 40 Mpx | Image 30000 × 30000 rejetée avant décodage |
| Risque de decompression bomb | `MAX_IMAGE_PIXELS` configuré et erreur Pillow interceptée | Test HTTP 413 |
| Orientation EXIF perdue | Rotation appliquée après validation | Test unitaire dédié |
| Chemins locaux exposés | Noms aléatoires et URL relative `/results/...` | Réponse `/api/save` contrôlée |

### 4.2 Moteur de détection

| Problème | Correction | Vérification |
|----------|------------|--------------|
| Réseau DNN partagé sans synchronisation | Verrou `_dnn_lock` autour de l'inférence | 12 requêtes concurrentes valides |
| Option OpenCV obsolète | Suppression de `setPreferableTarget` | Plus d'avertissement, résultats identiques |
| NMS éliminant les scores SVM négatifs | Fonction `_nms_indices` acceptant les scores négatifs | Test unitaire avec scores négatifs |
| Scores classiques susceptibles d'être présentés comme des probabilités | Formatage explicite : score SVM brut, Haar indisponible | Tests et interface vérifiés |
| Modèle DNN absent mal géré | Erreur explicite et bascule `auto` vers le classique | Test unitaire |

### 4.3 Caméra et interface Tkinter

| Problème | Correction | Vérification |
|----------|------------|--------------|
| État `running` non remis à zéro après erreur | Réinitialisation sur fin, erreur et exception `cv2.error` | Arrêt propre observé |
| Périphérique non libéré avant fallback | Libération puis nouvelle ouverture `CAP_DSHOW` | Webcam réelle ouverte |
| Worker écrivant dans Tkinter | File `_detection_queue` consommée par le thread UI | Détection continue stable |
| Arrêt caméra laissant l'image précédente | Restauration de l'image ou du placeholder | Vérifié dans l'interface |
| Échec d'écriture d'image ignoré | Contrôle du retour de `cv2.imwrite` | Message d'erreur explicite |
| Badges statiques | Nombre de modèles et version OpenCV dynamiques | Interface vérifiée |

### 4.4 Frontend

| Problème | Correction | Vérification |
|----------|------------|--------------|
| Canaux RGB inversés dans les couleurs | `rgbToCss` conserve l'ordre RGB | Couleurs des boîtes conformes |
| Comparateur mal aligné | `alignOriginalPreview()` applique la même géométrie aux deux images | Rectangles identiques `482,388,586,440` |
| Arrêt vidéo laissant la détection continue active | `stopVideoFile()` appelle `stopContinuous()` | `video-stop` : `running=false`, `continuous=false` |
| Libellé caméra générique | Affiche « Caméra locale » et la résolution réelle | Vérifié dans Edge |
| Accessibilité | `aria-label` sur vidéos/curseur/graphique, focus visible | Contrôle HTML/CSS |

### 4.5 Installation du modèle

| Problème | Correction | Vérification |
|----------|------------|--------------|
| Téléchargement sans contrôle d'intégrité | SHA-256 obligatoire des deux fichiers | Empreintes des fichiers présents identiques |
| Archive extraite directement | Extraction dans un dossier temporaire, puis déplacement après validation | Code relu et testé |
| Chemin d'extraction non sûr | Refus des chemins absolus et `..` | Contrôle du code |
| HTTPS en échec local | Fallback HTTP accepté uniquement avec vérification SHA-256 | Téléchargement de référence validé |
| Notebook incohérent avec le script | Mêmes contrôles dans les cellules Colab | JSON du notebook valide |

---

## 5. Résultats des tests

### 5.1 Tests automatisés

```powershell
cd RobotVisionAI
python -m unittest discover -s tests -v
```

Résultat : **18 tests, 18 réussis, 0 échec** (1,6 s).

- 9 tests détecteur : modèles, visage/yeux, seuil, scores, NMS, erreur DNN.
- 9 tests validation : MIME, vide, corrompu, taille, dimensions, EXIF, modes.

### 5.2 Détection sur images réelles

| Image | Mode | Résultat mesuré |
|-------|------|-----------------|
| `exemple_personnes.png` 640 × 480 | SSD, seuil 50 % | 2 personnes : 98,4 % et 61,3 % |
| `exemple_personnes.png` 640 × 480 | SSD, seuil 90 % | 1 personne : 98,4 % |
| `exemple_personnes.png` 640 × 480 | HOG/SVM | 1 personne, score brut +1,73 |
| `exemple_visage.jpg` 512 × 512 | Haar | 1 visage et 2 yeux |
| `exemple_visage.jpg` 512 × 512 | SSD | 1 personne : 91,1 % |

Les écarts de temps d'inférence observés (environ 0,11 à 0,22 s pour le SSD sur
ces images) dépendent de la charge de la machine et ne constituent pas une
mesure de performance généralisable.

### 5.3 API

| Test | Résultat |
|------|----------|
| `GET /` | HTTP 200 |
| `GET /api/health` | version 3.0.0 |
| `GET /api/model-info` | 5 modèles décrits |
| Modes `classique`, `dnn`, `auto` | HTTP 200, champ `mode` cohérent |
| Seuil hors limites / MIME invalide / mode inconnu | HTTP 400 |
| Image 30000 × 30000 | HTTP 413 avant décodage |
| `/api/save` | fichier écrit, URL relative, aucun chemin local |
| 12 requêtes simultanées | 12 réponses valides |
| CORS origine locale | `Access-Control-Allow-Origin` renvoyé |
| CORS origine externe | aucun en-tête d'autorisation |
| Préflight local | méthodes `GET, POST` autorisées |

### 5.4 Interface web (Edge headless)

- Chargement de `exemple_personnes.png` : 640 × 480.
- DNN à 50 % : 2 détections ; à 90 % : 1 détection ; classique : 1 HOG.
- Comparateur : rectangles original et annoté identiques, `clip-path` correct.
- Exports : PNG 405 265 octets, JSON 964 octets, CSV 164 octets.
- Caméra factice : 2 analyses continues, overlay 586 × 440, arrêt propre.
- Vidéo WebM VP8 640 × 480 : 2 analyses continues, retour à l'image, arrêt propre.
- Aucune exception JavaScript ni erreur console pendant le parcours final.

### 5.5 Bureau et caméra

- Interface Tkinter construite et utilisée en modes classique et DNN.
- Webcam physique : frames `480 × 640 × 3`, environ 27 FPS, détection continue.
- Arrêt de la caméra et libération correcte du périphérique.

### 5.6 Contrôles statiques

- `py_compile` : OK sur tous les modules et tests.
- `node --check static/js/app.js` : OK.
- `flake8 --max-line-length=99` : aucun défaut.
- `pip check` : aucune dépendance cassée.
- Notebook : JSON valide, 15 cellules.

### 5.7 Archive livrée sans modèle DNN

L'archive `RobotVisionAI_university.zip` a été extraite dans un dossier vierge
puis testée sans les fichiers SSD :

- 18 tests : 16 réussis, 2 ignorés explicitement.
- `GET /` → 200.
- `/api/health` → mode `classique`, 3 modèles, `dnn_available=false`.
- Détection classique → 1 personne.
- API `dnn` → HTTP 400 explicite, sans plantage.

Les seules modifications ultérieures portent sur la documentation, pas sur le
code applicatif.

---

## 6. Sécurité

- Taille d'upload limitée à 10 Mo et 40 mégapixels.
- Types MIME contrôlés ; contenu réellement décodé avant inférence.
- Noms de fichiers de sortie générés aléatoirement.
- CORS restreint aux origines locales.
- Aucun secret, jeton ou identifiant dans le code.
- Téléchargement du modèle vérifié par SHA-256 avant installation.
- Extraction d'archive protégée contre les chemins malveillants.
- Exception DNN sérialisée par verrou pour les requêtes concurrentes.

---

## 7. Limites connues et non testé

- Le notebook n'a pas été exécuté dans Google Colab.
- Firefox et Safari ne sont pas testés.
- La webcam physique dans le navigateur n'est pas testée ; le test navigateur
  utilise la caméra factice de Chromium/Edge.
- Le test vidéo utilise un WebM VP8 ; le support MP4 H.264 dépend du navigateur.
- Aucun test de charge au-delà de 12 requêtes simultanées.
- Le SSD COCO reste limité à ses 80 classes et peut produire de faux positifs.
- Haar est sensible à la lumière et aux visages de profil.
- Aucun suivi d'objet entre frames et aucune commande de robot.

---

## 8. Reproductibilité

```powershell
cd RobotVisionAI
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m unittest discover -s tests -v
uvicorn app:app
```

Interface : `http://127.0.0.1:8000`  
Documentation API : `http://127.0.0.1:8000/docs`

Le modèle DNN optionnel s'installe avec :

```powershell
python scripts/telecharger_modele_ssd.py
```

---

## 9. Conclusion

Les anomalies fonctionnelles, de sécurité et d'interface identifiées pendant
l'audit ont été corrigées et vérifiées. L'application est cohérente avec ce
qu'elle annonce : les scores sont honnêtes, le mode réellement utilisé est
affiché, les erreurs sont explicites et les limites sont documentées.

La version auditée est adaptée à une démonstration universitaire, à condition de
conserver les images d'exemple et, pour le mode Deep Learning, d'installer le
modèle SSD avec le script fourni.
