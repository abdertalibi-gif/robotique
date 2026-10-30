# RobotVision AI — Guide de démonstration et texte oral

**Exposé 14 : TensorFlow, Keras, Google Colab et OpenCV — Applications en
intelligence artificielle et en robotique.**

Ce document prépare une démonstration de **5 à 10 minutes** et fournit un
**texte oral** prêt à être adapté. Les étapes 1 à 9 durent environ 5 minutes ;
la section « Pour aller vers 10 minutes » propose des approfondissements.

---

## 1. Avant de commencer (préparation technique)

1. Activer l'environnement virtuel et lancer le serveur :

   ```powershell
   .venv\Scripts\Activate.ps1
   uvicorn app:app --reload
   ```

2. Ouvrir **http://127.0.0.1:8000** avant l'exposé.
3. Vérifier le badge en haut à droite :
   - « **Modèle Deep Learning disponible** » : le modèle SSD est installé ;
   - « **Mode classique OpenCV** » : mode classique (suffisant pour la démo).
4. Préparer **deux images** dans un dossier facile d'accès :
   - une photo avec un **visage** (test du mode classique) ;
   - une photo avec une **personne et/ou une voiture** (test du mode Deep Learning).
5. Fermer Teams/Zoom/OBS pour libérer la caméra.
6. Prévoir un plan B si la caméra échoue : la démo d'images suffit.

---

## 2. Scénario de démonstration (5 à 10 minutes)

### Étape 1 — Présenter l'interface (30 s)

> « Voici RobotVision AI. À gauche, les sources, le choix du moteur et le seuil
> de confiance. Au centre, l'aperçu de l'image, de la vidéo ou de la caméra. À
> droite, les résultats : classe, score disponible et boîte englobante. En bas,
> les statistiques et l'historique. »

Montrer le badge du mode actif, la carte « Informations sur le modèle » et la
liste dépliable des modèles avec leur statut réel.

### Étape 2 — Charger une image (30 s)

Cliquer sur **Image**, choisir la photo avec un visage.

> « L'image est lue localement par le navigateur, puis envoyée au serveur
> FastAPI qui la décode avec OpenCV. »

### Étape 3 — Lancer la détection (45 s)

Choisir **Classique OpenCV**, cliquer sur **Détecter**.

> « OpenCV convertit l'image en niveaux de gris, égalise le contraste, puis
> applique la cascade de Haar pour les visages et les yeux. Le nombre affiché
> est le nombre réel de détections. Les cascades Haar ne fournissent pas de
> probabilité : l'interface affiche donc “Score non disponible”, au lieu
> d'inventer un pourcentage. »

### Étape 4 — Passer en Deep Learning (45 s)

Choisir **Deep Learning (SSD MobileNet V2)**, relancer la détection sur une
photo contenant une personne ou une voiture.

> « Ici, le modèle SSD MobileNet V2, entraîné sur les 80 classes COCO, propose
> plusieurs objets. Le score affiché est la probabilité réelle produite par le
> réseau. Le modèle a été entraîné avec TensorFlow, mais il est exécuté ici par
> OpenCV avec `cv2.dnn` : c'est le lien entraînement / exécution. »

Faire remarquer le **temps d'analyse** et le **nombre de détections**.

### Étape 5 — Seuil de confiance (30 s)

Monter le curseur de **50 % à 90 %**, relancer la détection.

> « Le seuil filtre les détections dont la probabilité est trop faible. À 90 %,
> le modèle ne garde que les objets les plus sûrs. Ce réglage n'existe que pour
> le Deep Learning : Haar et HOG/SVM ne fournissent pas de probabilité, donc le
> curseur est automatiquement désactivé en mode classique. »

### Étape 6 — Vidéo et comparaison (40 s)

Cliquer sur **Vidéo**, choisir un fichier local, activer **Détection continue**.

> « La vidéo est lue dans le navigateur, puis chaque frame est envoyée au
> serveur. Les boîtes sont dessinées au-dessus du flux ; les analyses restent
> limitées à environ deux par seconde pour ne pas saturer le CPU. »

Revenir sur l'image, cocher **Comparer original / annoté** et déplacer le
curseur, puis exporter en **PNG**, **JSON** ou **CSV**.

> « On peut comparer l'image d'origine et le résultat, puis exporter les
> détections pour les réutiliser dans un autre programme. »

### Étape 7 — Caméra (45 s, si disponible)

Cliquer sur **Caméra**, autoriser l'accès, puis sur **Détection continue**.

> « La capture se fait dans le navigateur avec getUserMedia. Chaque frame est
> envoyée au serveur ; les boîtes sont dessinées au-dessus de la vidéo. Le flux
> n'est pas bloqué : les analyses sont limitées à environ deux par seconde et
> exécutées dans un thread de travail côté serveur. »

Si la caméra échoue, expliquer le message d'erreur affiché (permission refusée,
caméra occupée) : c'est aussi une preuve de gestion d'erreurs.

### Étape 8 — Statistiques et enregistrement (20 s)

Montrer le panneau **Statistiques & historique** (analyses, détections cumulées,
temps moyen, FPS, graphique). Cliquer sur **Enregistrer** pour télécharger le
PNG, puis sur **Serveur** pour l'écrire dans `results/`.

> « L'image annotée est écrite dans le dossier results et reste consultable
> via le lien affiché. Les statistiques donnent une idée du coût de l'inférence
> et du débit du flux. »

### Étape 9 — Conclusion (30 s)

> « Ce projet illustre la chaîne perception d'un robot : caméra, prétraitement
> OpenCV, modèle d'IA, résultats, interface. En robotique, la même brique peut
> servir au contrôle qualité, à la navigation d'un robot mobile ou à la
> manipulation d'objets. Le programme ne commande pas de robot : il fournit la
> perception. Le notebook Colab montre, lui, comment TensorFlow et Keras
> servent à entraîner un modèle. »

### Pour aller vers 10 minutes (2 à 3 minutes)

Choisir deux approfondissements parmi les quatre :

1. **Architecture (45 s)** : montrer que le navigateur capture l'image, que
   FastAPI la valide, qu'OpenCV exécute l'inférence dans un thread de travail
   et que le résultat revient en base64. Le serveur sérialise les inférences
   pour protéger le modèle DNN partagé.
2. **TensorFlow / Keras / Colab (45 s)** : ouvrir le notebook et expliquer la
   séparation entraînement (TensorFlow/Keras, éventuellement sur GPU Colab) et
   exécution (OpenCV `cv2.dnn`, sans TensorFlow installé).
3. **Limites et esprit critique (45 s)** : Haar est sensible à la lumière et
   aux visages de face ; HOG/SVM renvoie un score brut, pas une probabilité ;
   le SSD COCO est limité à ses 80 classes et peut se tromper. Aucun résultat
   n'est inventé : chaque score affiché vient du modèle.
4. **Robotique (30 s)** : relier la chaîne perception à un cas réel (contrôle
   qualité, détection d'obstacles, tri d'objets) et préciser que ce projet ne
   commande aucun actionneur.

---

## 3. Texte oral (environ 2 minutes 30)

> Bonjour. Je vais vous présenter RobotVision AI, une application de vision par
> ordinateur qui illustre le thème de l'exposé : TensorFlow, Keras, Google Colab
> et OpenCV appliqués à l'intelligence artificielle et à la robotique.
>
> Le principe est simple : un robot doit d'abord percevoir son environnement.
> Ici, la caméra ou une image fournit les données. OpenCV les prépare :
> conversion en niveaux de gris, égalisation du contraste, redimensionnement.
> Ensuite, un modèle de détection analyse l'image et renvoie des classes et des
> boîtes englobantes. Enfin, l'interface affiche les résultats.
>
> L'application propose deux moteurs. Le premier est classique : des cascades de
> Haar détectent les visages et les yeux, et un détecteur HOG-SVM repère les
> personnes. Ces méthodes sont rapides et ne nécessitent aucun entraînement,
> mais elles sont sensibles à l'éclairage et ne fournissent pas de probabilité
> fiable. C'est pourquoi l'interface affiche honnêtement « Score non
> disponible » pour Haar, et un score brut pour HOG-SVM.
>
> Le second moteur est un réseau de neurones : SSD MobileNet V2, entraîné sur
> les 80 classes du jeu de données COCO. Ce modèle a été entraîné avec
> TensorFlow. À l'exécution, pourtant, nous n'avons pas besoin de TensorFlow :
> OpenCV charge le graphe gelé avec cv2.dnn et exécute l'inférence. Cette
> séparation est importante : l'entraînement se fait hors ligne, l'exécution se
> fait sur le robot ou sur un ordinateur, avec des contraintes de taille et de
> vitesse.
>
> C'est là qu'interviennent Keras et Google Colab. Keras permet de construire et
> d'entraîner un modèle avec très peu de code. Colab fournit un GPU gratuit et
> un environnement prêt à l'emploi, sans installation locale. Le notebook fourni
> montre les deux étapes : on y charge le modèle SSD avec OpenCV, puis on
> entraîne un petit classifieur Keras pour expliquer la démarche.
>
> Dans l'interface, on peut ouvrir une image, une vidéo locale ou activer la
> caméra, lancer une détection ponctuelle ou continue, et enregistrer le
> résultat. On peut aussi régler un seuil de confiance pour ne garder que les
> détections les plus sûres, comparer l'image d'origine et l'image annotée,
> exporter les résultats en PNG, JSON ou CSV, et suivre des statistiques :
> nombre d'analyses, détections cumulées, temps d'inférence moyen et FPS.
> Chaque score affiché provient réellement du modèle. Le nombre de détections,
> le temps d'analyse et le mode utilisé sont également affichés.
>
> En robotique, cette brique de perception peut servir au contrôle qualité sur
> une chaîne de production, à la détection d'obstacles pour un robot mobile ou
> au tri d'objets. Notre programme ne pilote pas directement un robot : il
> fournit l'information visuelle qu'un programme de commande pourrait ensuite
> exploiter.
>
> Pour conclure : OpenCV apporte la vision et l'exécution temps réel,
> TensorFlow et Keras apportent l'apprentissage, et Colab rend l'entraînement
> accessible. RobotVision AI relie ces briques dans une démonstration concrète
> et vérifiable.

---

## 4. Questions probables du jury

**Pourquoi ne pas utiliser TensorFlow dans l'application ?**
> Parce que le modèle est déjà entraîné. OpenCV suffit pour l'exécuter, avec
> moins de dépendances et un démarrage plus rapide. TensorFlow reste utile pour
> réentraîner ou modifier le modèle.

**Le score Haar est-il une probabilité ?**
> Non. OpenCV ne fournit pas de score calibré pour les cascades. Nous affichons
> donc « Score non disponible ». Pour HOG-SVM, la valeur est une sortie brute de
> la fonction de décision, pas une probabilité ; elle est affichée comme score
> SVM.

**À quoi sert le seuil de confiance ?**
> Il fixe la probabilité minimale pour accepter une détection. À 50 %, on garde
> plus d'objets mais avec plus de faux positifs ; à 90 %, on garde les détections
> les plus sûres. Il n'est appliqué qu'au DNN, car Haar et HOG/SVM ne donnent pas
> de probabilité.

**Comment fonctionne la vidéo ?**
> Le fichier est lu localement par le navigateur. Chaque frame analysée est
> envoyée au serveur, qui renvoie une image annotée ; le navigateur affiche le
> flux et dessine les boîtes. La détection continue est volontairement limitée à
> environ deux analyses par seconde.

**Que contiennent les exports ?**
> Le PNG est l'image annotée. Le JSON contient le mode, le modèle, le seuil, le
> temps, la résolution et toutes les détections. Le CSV contient une ligne par
> détection, pratique pour un tableur ou un autre programme.

**Pourquoi SSD MobileNet et pas YOLO ?**
> SSD MobileNet est léger, disponible au format TensorFlow et directement
> compatible avec `cv2.dnn`, sans dépendance supplémentaire. YOLO serait un
> choix valable, mais demanderait un autre format et un post-traitement
> spécifique.

**Comment améliorer la précision ?**
> Utiliser un modèle plus récent, augmenter la résolution d'entrée, entraîner
> sur des images proches du contexte robotique, ou combiner détection et suivi
> temporel.

**Est-ce que le programme commande un robot ?**
> Non. Il réalise la perception. La commande serait un module séparé qui
> consomme les détections (par exemple via une API) et pilote les moteurs.

**Quelle est la limite de la détection continue ?**
> Environ deux analyses par seconde pour préserver la fluidité et éviter de
> saturer le CPU. Un système embarqué utiliserait un modèle plus léger ou un
> accélérateur matériel.

---

## 5. Ce qu'il faut vérifier juste avant l'exposé

- [ ] Le serveur répond sur http://127.0.0.1:8000.
- [ ] Le mode affiché correspond à ce que je veux montrer.
- [ ] Les deux images de test sont accessibles.
- [ ] Une vidéo de test (MP4 H.264 ou WebM) est accessible.
- [ ] Le seuil de confiance est réglé sur 50 % au départ.
- [ ] La caméra est libre et autorisée dans le navigateur.
- [ ] Le dossier `results/` est accessible pour montrer l'image enregistrée.
- [ ] Je sais expliquer la différence entre score Haar, score SVM et probabilité DNN.
- [ ] Je sais expliquer le seuil, les exports et les statistiques.
