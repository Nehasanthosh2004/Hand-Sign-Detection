import cv2
from cvzone.HandTrackingModule import HandDetector
from cvzone.ClassificationModule import Classifier
import numpy as np
import math

# Webcam
cap = cv2.VideoCapture(0)

# Hand detector
detector = HandDetector(maxHands=1)

# Classifier
classifier = Classifier("Model/keras_model.h5", "Model/labels.txt")

offset = 20
imgSize = 300

labels = ["A", "B", "C"]

while True:

    success, img = cap.read()

    if not success:
        break

    # Detect hands
    hands, img = detector.findHands(img, draw=False)

    if hands:

        hand = hands[0]
        x, y, w, h = hand["bbox"]

        # Create white image
        imgWhite = np.ones((imgSize, imgSize, 3), np.uint8) * 255

        # Prevent crop outside image
        hImg, wImg, _ = img.shape

        x1 = max(0, x - offset)
        y1 = max(0, y - offset)
        x2 = min(wImg, x + w + offset)
        y2 = min(hImg, y + h + offset)

        imgCrop = img[y1:y2, x1:x2]

        # Skip empty crop
        if imgCrop.size != 0:

            aspectRatio = h / w

            if aspectRatio > 1:

                k = imgSize / h
                wCal = math.ceil(k * w)

                imgResize = cv2.resize(imgCrop, (wCal, imgSize))

                wGap = math.ceil((imgSize - wCal) / 2)

                imgWhite[:, wGap:wCal + wGap] = imgResize
                prediction, index = classifier.getPrediction(imgWhite, draw=False)
                print(prediction,index)

            else:

                k = imgSize / w
                hCal = math.ceil(k * h)

                imgResize = cv2.resize(imgCrop, (imgSize, hCal))

                hGap = math.ceil((imgSize - hCal) / 2)

                imgWhite[hGap:hCal + hGap, :] = imgResize

            # Prediction
                prediction, index = classifier.getPrediction(imgWhite, draw=False)

            # Draw bounding box
            cv2.rectangle(
                img,
                (x - offset, y - offset - 50),
                (x - offset + 100, y - offset),
                (255, 0, 255),
                cv2.FILLED,
            )

            cv2.putText(
                img,
                labels[index],
                (x, y - 20),
                cv2.FONT_HERSHEY_COMPLEX,
                1.5,
                (255, 255, 255),
                2,
            )

            cv2.rectangle(
                img,
                (x - offset, y - offset),
                (x + w + offset, y + h + offset),
                (255, 0, 255),
                4,
            )

            print(prediction, index)

            cv2.imshow("ImageCrop", imgCrop)
            cv2.imshow("ImageWhite", imgWhite)

    cv2.imshow("Image", img)

    key = cv2.waitKey(1)

    if key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()