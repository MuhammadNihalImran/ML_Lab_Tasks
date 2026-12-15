
import cv2
import mediapipe as mp
import math
import datetime
from collections import deque

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(0)

wrist_history = deque(maxlen=20)

while True:

    ret, frame = cap.read()

    if not ret:
        print("Camera not detected!")
        break

    frame = cv2.flip(frame, 1)

    height, width, _ = frame.shape

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb_frame)

    gesture = "No Hand Detected"

    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            lm = hand_landmarks.landmark

            # Check four fingers
            tips = [8, 12, 16, 20]
            pips = [6, 10, 14, 18]

            finger_states = []

            for tip, pip in zip(tips, pips):
                finger_states.append(lm[tip].y < lm[pip].y)

            finger_count = sum(finger_states)

            # Check thumb and index finger distance
            x1, y1 = int(lm[4].x * width), int(lm[4].y * height)
            x2, y2 = int(lm[8].x * width), int(lm[8].y * height)

            distance = math.hypot(x2 - x1, y2 - y1)

            # Recognize gestures
            if distance < 40 and all(finger_states[1:]):

                gesture = "OK Sign"
                wrist_history.clear()

            elif all(finger_states):

                gesture = "Open Palm"

                wrist_history.append(lm[0].x)

                if len(wrist_history) == 20:

                    changes = []

                    for i in range(1, len(wrist_history)):

                        diff = wrist_history[i] - wrist_history[i - 1]

                        if abs(diff) > 0.015:
                            changes.append(1 if diff > 0 else -1)

                    direction_changes = sum(
                        changes[i] != changes[i - 1]
                        for i in range(1, len(changes))
                    )

                    movement = max(wrist_history) - min(wrist_history)

                    if direction_changes >= 3 and movement > 0.12:
                        gesture = "Goodbye / Waving"

            else:

                wrist_history.clear()

                if finger_count == 0:
                    gesture = "Fist"

                elif finger_count == 2 and all(finger_states[:2]):
                    gesture = "Victory"

                else:
                    gesture = f"{finger_count} Fingers"

            # Draw hand landmarks
            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            # Calculate bounding box
            x_coordinates = [int(point.x * width) for point in lm]
            y_coordinates = [int(point.y * height) for point in lm]

            x_min = max(0, min(x_coordinates) - 20)
            y_min = max(0, min(y_coordinates) - 20)

            x_max = min(width, max(x_coordinates) + 20)
            y_max = min(height, max(y_coordinates) + 20)

            # Draw rectangle
            cv2.rectangle(
                frame,
                (x_min, y_min),
                (x_max, y_max),
                (0, 255, 0),
                2
            )

            # Display gesture label
            cv2.putText(
                frame,
                gesture,
                (x_min, max(30, y_min - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

    # Display webcam frame
    cv2.imshow("Hand Gesture Recognition", frame)

    # Keyboard controls
    key = cv2.waitKey(1) & 0xFF

    # Save output image by pressing S
    if key == ord('s'):

        filename = datetime.datetime.now().strftime(
            "hand_gesture_%Y%m%d_%H%M%S.jpg"
        )

        cv2.imwrite(filename, frame)

        print("Image saved:", filename)

    # Close webcam by pressing Q
    if key == ord('q'):
        break

# Release resources
cap.release()
hands.close()
cv2.destroyAllWindows()

print("Hand Gesture Recognition Closed!")
