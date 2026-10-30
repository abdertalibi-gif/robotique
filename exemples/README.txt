Images d'exemple pour tester RobotVision AI
===========================================

- exemple_visage.jpg    : portrait avec un visage (test des cascades Haar)
- exemple_personnes.png : deux personnes (test HOG/SVM et SSD MobileNet)

Source : images d'exemple du projet OpenCV (licence BSD-3-Clause).
Utilisation pédagogique uniquement.

Test rapide en ligne de commande :

    python -c "import cv2; from detector import ObjectDetector; d=ObjectDetector(); img=cv2.imread('exemples/exemple_personnes.png'); a,dets,ms=d.detect(img,'auto'); print(d.last_mode, len(dets), ms); [print(x['type'], x['score_text']) for x in dets]"
