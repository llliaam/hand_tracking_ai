import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

tip_ids = [4, 8, 12, 16, 20]

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)
    
    finger_count = 0

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            lm = hand_landmarks.landmark
            hand_label = result.multi_handedness[0].classification[0].label

            #ibu jari 
            if hand_label == "Right":
                if lm[4].x > lm[3].x and lm[4].y < lm[3].y:
                    finger_count +=1
            else:
                if lm[4].x < lm[3].x and lm[4].y < lm[3].y:
                    finger_count+=1
            finger_tips = [8, 12, 16, 20]
            finger_mcps = [5, 9, 13, 17]

            for tip, mcp in zip(finger_tips, finger_mcps):
                if lm[tip].y < lm[mcp].y:
                    finger_count+= 1
            mp_draw.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
            )

    cv2.putText(
            frame,
            f"Jumlah Jari: {finger_count}",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            2
        )

    cv2.imshow("Finger Counter", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows
