"""
scripts/telecharger_modele_ssd.py
=================================

Télécharge MANUELLEMENT le modèle de détection Deep Learning optionnel
utilisé par RobotVision AI.

Modèle : SSD MobileNet V2 entraîné sur le jeu de données COCO (80 classes).
Source officielle : TensorFlow Object Detection Model Zoo
    http://download.tensorflow.org/models/object_detection/ssd_mobilenet_v2_coco_2018_03_29.tar.gz
Configuration OpenCV (.pbtxt) :
    https://github.com/opencv/opencv_extra (dossier testdata/dnn)

Ce script n'est jamais exécuté automatiquement par l'application : il faut
le lancer explicitement. Il place les fichiers dans ``models/dnn/`` :

    models/dnn/frozen_inference_graph.pb
    models/dnn/ssd_mobilenet_v2_coco_2018_03_29.pbtxt

Usage :
    python scripts/telecharger_modele_ssd.py            (demande confirmation)
    python scripts/telecharger_modele_ssd.py --yes      (sans confirmation)
    python scripts/telecharger_modele_ssd.py --dossier autre/dossier
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

# HTTPS d'abord ; repli HTTP uniquement parce que l'ancien serveur TensorFlow
# présente parfois un certificat invalide. L'intégrité est garantie par le
# SHA-256 ci-dessous, jamais par le transport.
MODELE_URLS = (
    "https://download.tensorflow.org/models/object_detection/"
    "ssd_mobilenet_v2_coco_2018_03_29.tar.gz",
    "http://download.tensorflow.org/models/object_detection/"
    "ssd_mobilenet_v2_coco_2018_03_29.tar.gz",
)
PBTXT_URL = (
    "https://raw.githubusercontent.com/opencv/opencv_extra/4.x/testdata/dnn/"
    "ssd_mobilenet_v2_coco_2018_03_29.pbtxt"
)
NOM_PB = "frozen_inference_graph.pb"
NOM_PBTXT = "ssd_mobilenet_v2_coco_2018_03_29.pbtxt"
SHA256_PB = "2a8d8a89d695842e60d8c6d144181100555563e21acf2fa1e8f561fec5c3c6ad"
SHA256_PBTXT = "cfbecf9447c384403ef5cf695f4cd0bb4840c1312938280350639a9a8e82d303"
TAILLE_MIN_PB = 10 * 1024 * 1024  # 10 Mo minimum pour un graphe valide


def _telecharger(url: str, destination: Path, description: str) -> None:
    """Télécharge une URL vers un fichier avec une progression simple."""
    print(f"-> Téléchargement {description}...")
    print(f"   {url}")
    with urllib.request.urlopen(url, timeout=60) as reponse:
        total = int(reponse.headers.get("Content-Length") or 0)
        recus = 0
        with destination.open("wb") as sortie:
            while True:
                bloc = reponse.read(1024 * 1024)
                if not bloc:
                    break
                sortie.write(bloc)
                recus += len(bloc)
                if total:
                    pourcentage = min(100.0, recus * 100.0 / total)
                    print(f"\r   Progression : {pourcentage:5.1f} %", end="", flush=True)
    print("\r   Téléchargement terminé.          ")


def _telecharger_modele(destination: Path) -> None:
    """Essaie les URLs dans l'ordre jusqu'à obtenir l'archive."""
    derniere_erreur = None
    for url in MODELE_URLS:
        try:
            _telecharger(url, destination, "de l'archive TensorFlow")
            return
        except (urllib.error.URLError, TimeoutError, OSError) as erreur:
            derniere_erreur = erreur
            print(f"\n   Échec avec cette URL : {erreur}")
    raise RuntimeError(f"Toutes les URLs ont échoué : {derniere_erreur}")


def _sha256(chemin: Path) -> str:
    """Calcule l'empreinte SHA-256 d'un fichier (traçabilité)."""
    digest = hashlib.sha256()
    with chemin.open("rb") as flux:
        for bloc in iter(lambda: flux.read(1024 * 1024), b""):
            digest.update(bloc)
    return digest.hexdigest()


def _verifier_empreinte(chemin: Path, attendu: str, nom: str) -> bool:
    """Vérifie l'intégrité d'un fichier téléchargé."""
    obtenu = _sha256(chemin)
    if obtenu != attendu:
        print(f"[ERREUR] Empreinte SHA-256 de {nom} incorrecte.")
        print(f"   attendu : {attendu}")
        print(f"   obtenu  : {obtenu}")
        return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dossier",
        default=None,
        help="Dossier de destination (par défaut : <projet>/models/dnn)",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Ne pas demander de confirmation avant le téléchargement",
    )
    args = parser.parse_args()
    racine_projet = Path(__file__).resolve().parent.parent
    destination = (
        Path(args.dossier).resolve() if args.dossier else racine_projet / "models" / "dnn"
    )
    destination.mkdir(parents=True, exist_ok=True)
    print("=" * 68)
    print(" RobotVision AI - installation du modèle SSD MobileNet V2 (COCO)")
    print("=" * 68)
    print(f"Destination : {destination}")
    print("Fichiers attendus : frozen_inference_graph.pb + *.pbtxt")
    print("Le modèle sera chargé par OpenCV (cv2.dnn), sans TensorFlow à l'exécution.")
    print()
    if not args.yes:
        reponse = input("Télécharger le modèle (~190 Mo compressés) ? [o/N] ").strip().lower()
        if reponse not in {"o", "oui", "y", "yes"}:
            print("Opération annulée.")
            return 1
    with tempfile.TemporaryDirectory() as temporaire:
        temporaire = Path(temporaire)
        archive = temporaire / "modele.tar.gz"
        pbtxt_temporaire = temporaire / NOM_PBTXT
        pb_temporaire = temporaire / NOM_PB
        try:
            _telecharger_modele(archive)
            _telecharger(
                PBTXT_URL, pbtxt_temporaire, "de la configuration OpenCV"
            )
        except Exception as erreur:  # pragma: no cover - dépend du réseau
            print(f"\n[ERREUR] Téléchargement impossible : {erreur}")
            print("Vérifiez votre connexion Internet puis relancez le script.")
            return 2

        if not _verifier_empreinte(pbtxt_temporaire, SHA256_PBTXT, NOM_PBTXT):
            return 6

        print("-> Extraction du graphe gelé...")
        try:
            with tarfile.open(archive, "r:gz") as tar:
                membre = None
                for element in tar.getmembers():
                    if element.isfile() and element.name.endswith(NOM_PB):
                        membre = element
                        break
                if membre is None:
                    print(f"[ERREUR] {NOM_PB} introuvable dans l'archive.")
                    return 3
                source = tar.extractfile(membre)
                if source is None:
                    print("[ERREUR] Extraction du graphe impossible.")
                    return 3
                with pb_temporaire.open("wb") as sortie:
                    shutil.copyfileobj(source, sortie)
        except (tarfile.TarError, OSError) as erreur:
            print(f"[ERREUR] Archive illisible : {erreur}")
            return 3

        if not _verifier_empreinte(pb_temporaire, SHA256_PB, NOM_PB):
            return 6

        # Les fichiers ne remplacent les anciens qu'après vérification.
        shutil.move(str(pb_temporaire), str(destination / NOM_PB))
        shutil.move(str(pbtxt_temporaire), str(destination / NOM_PBTXT))

    graphe = destination / NOM_PB
    taille = graphe.stat().st_size
    if taille < TAILLE_MIN_PB:
        print(f"[ERREUR] Le fichier {NOM_PB} semble incomplet ({taille} octets).")
        return 4
    print()
    print("Installation terminée :")
    for fichier in (graphe, destination / NOM_PBTXT):
        print(f"  - {fichier.name} ({fichier.stat().st_size} octets)")
        print(f"    SHA-256 : {_sha256(fichier)}")
    print()
    print("Vérification du chargement par OpenCV...")
    try:
        import cv2
        net = cv2.dnn.readNetFromTensorflow(
            str(graphe), str(destination / NOM_PBTXT)
        )
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        print("   OK : le réseau a été chargé par OpenCV.")
    except Exception as erreur:
        print(f"   [ATTENTION] Chargement impossible : {erreur}")
        return 5
    print()
    print("Terminé. Relancez l'application : le mode 'auto' utilisera le Deep Learning.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
