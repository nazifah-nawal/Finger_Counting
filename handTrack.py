import cv2
import mediapipe as mp
import time

# 1. This is to initialize the webcame
cap = cv2.VideoCapture(0)

# 2. for the mediapipe functions
mpHands = mp.solutions.hands
hands = mpHands.Hands(max_num_hands=1)
mpDraw = mp.solutions.drawing_utils

# 3. Fixed values for fingertip landmarks (Net e ache)
tipIds = [4, 8, 12, 16, 20]  # Thumb, Index, Middle, Ring, Pinky

while True:
    success, img = cap.read()  # Webcam theke frame porbe
    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Converting to RGB
    results = hands.process(imgRGB)  # finding hands from frames

    lmList = []  # List to store landmark positions

    if results.multi_hand_landmarks:  # If any hand is detected
        handLms = results.multi_hand_landmarks[0]  # storing  the first hand
        for id, lm in enumerate(handLms.landmark):
            # Cartesian to pixel coordinates
            h, w, c = img.shape
            cx, cy = int(lm.x * w), int(lm.y * h)
            lmList.append((cx, cy))

        mpDraw.draw_landmarks(img, handLms, mpHands.HAND_CONNECTIONS)

        # Finger counting logic
        fingers = []

        # Thumb
        if lmList[tipIds[0]][0] > lmList[tipIds[0]-1][0]:
            fingers.append(1)  # Thumb is open
        else:
            fingers.append(0)

        # Other 4 fingers
        for id in range(1, 5):
            if lmList[tipIds[id]][1] < lmList[tipIds[id]-2][1]:  # Tip is above the second joint
                fingers.append(1)  # Finger is open
            else:
                fingers.append(0)

        totalFingers = fingers.count(1)  # Count fingers that are open

        # Display count
        cv2.putText(img, f'Fingers: {totalFingers}', (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 0, 0), 3)

    cv2.imshow("Image", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):  # this means Press 'q' to exit
        break

cap.release()
cv2.destroyAllWindows()
