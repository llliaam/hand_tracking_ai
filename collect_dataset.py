import cv2
import mediapipe as mp
import csv
import numpy as np

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=2)
mp_draw = mp.solutions.drawing_utils

def count_fingers(hand_landmarks, handedness):
    lm = hand_landmarks.landmark
    fingers = []

    # ibu jari nigger nyusahin
    if handedness == "Right":
        fingers.append(lm[4].x < lm[3].x and lm[4].y < lm[2].y)
    else:
        fingers.append(lm[4].x > lm[3].x and lm[4].y < lm[2].y)

    # jari laen nigas
    tips = [8, 12, 16, 20]
    pips = [6, 10, 14, 18]

    for tip, pip in zip(tips, pips):
        fingers.append(lm[tip].y < lm[pip].y)

    return fingers.count(True)

cap = cv2.VideoCapture(0)

label = input("Masukkan jumlah jari: ")

with open("hand_dataset.csv", mode="a", newline="") as f:
    writer = csv.writer(f)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        data_row = []
        
        finger_count = 0

        if result.multi_hand_landmarks:
            for i, hand_landmarks in enumerate(result.multi_hand_landmarks):
                handedness = result.multi_handedness[i].classification[0].label
                finger_count += count_fingers(hand_landmarks, handedness)

                for lm in hand_landmarks.landmark:
                    data_row.extend([lm.x, lm.y, lm.z])
                    
        while len(data_row) < 126:
            data_row.extend([0, 0, 0])
        
        data_row.append(label)
        writer.writerow(data_row)

        cv2.putText(
            frame,
            f"Label: {label}",
            (30,50),
            0,
            1.0,
            (0, 255, 0),
            2
        )

        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:
                mp_draw.draw_landmarks(
                    frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
                )
        cv2.putText(
            frame,
            "Mode: Collect Dataset",
            (30, 30),
            0,
            0.8,
            (255, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Rule-based Count: {finger_count}",
            (30, 90),
            0,
            0.8,
            (0, 200, 255),
            2
        )


        cv2.imshow("Collect Dataset", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

cap.release()
cv2.destroyAllWindows()