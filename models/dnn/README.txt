Modèle Deep Learning optionnel (SSD MobileNet V2 - COCO)
========================================================

Ce dossier accueille le modèle si vous l'installez :

    frozen_inference_graph.pb
    ssd_mobilenet_v2_coco_2018_03_29.pbtxt

Installation (manuelle, jamais automatique) :

    python scripts/telecharger_modele_ssd.py

Sans ces fichiers, l'application fonctionne en mode classique OpenCV
(Haar Cascades + HOG/SVM) et l'indique clairement dans l'interface.

Ces fichiers volumineux ne sont pas inclus dans l'archive du projet.
