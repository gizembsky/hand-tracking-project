import cv2
import numpy as np
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

model_path = "hand_landmarker.task"

base_options = python.BaseOptions(model_asset_path=model_path)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1
)

detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)

canvas = None
prev_x, prev_y = None, None

colors = [
    (255, 255, 255),  # beyaz
    (0, 0, 255),      # kırmızı
    (0, 255, 0),      # yeşil
    (255, 0, 0),      # mavi
    (0, 255, 255),    # sarı
]

color_names = ["BEYAZ", "KIRMIZI", "YESIL", "MAVI", "SARI"]

current_color_index = 0
brush_size = 8
eraser_mode = False


def get_point(landmark, w, h):
    return int(landmark.x * w), int(landmark.y * h)


def distance(p1, p2, w, h):
    x1, y1 = get_point(p1, w, h)
    x2, y2 = get_point(p2, w, h)
    return ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5


def finger_is_open(tip, pip):
    return tip.y < pip.y


def detect_gesture(hand_landmarks, w, h):
    thumb_tip = hand_landmarks[4]
    index_tip = hand_landmarks[8]

    index_open = finger_is_open(hand_landmarks[8], hand_landmarks[6])
    middle_open = finger_is_open(hand_landmarks[12], hand_landmarks[10])
    ring_open = finger_is_open(hand_landmarks[16], hand_landmarks[14])
    pinky_open = finger_is_open(hand_landmarks[20], hand_landmarks[18])

    pinch = distance(thumb_tip, index_tip, w, h) < 45

    if pinch:
        return "DRAW"

    if index_open and middle_open and not ring_open and not pinky_open:
        return "COLOR"

    if index_open and middle_open and ring_open and not pinky_open:
        return "BRUSH"

    if index_open and middle_open and ring_open and pinky_open:
        return "STOP"

    if not index_open and not middle_open and not ring_open and not pinky_open:
        return "ERASER"

    return "STOP"


last_gesture = ""

while True:
    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    if canvas is None:
        canvas = np.zeros_like(frame)

    h, w, _ = frame.shape

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    result = detector.detect(mp_image)

    gesture = "NO HAND"

    if result.hand_landmarks:
        hand_landmarks = result.hand_landmarks[0]
        gesture = detect_gesture(hand_landmarks, w, h)

        index_tip = hand_landmarks[8]
        x, y = get_point(index_tip, w, h)

        if gesture == "DRAW":
            eraser_mode = False
            draw_color = colors[current_color_index]

            cv2.circle(frame, (x, y), brush_size + 4, draw_color, -1)

            if prev_x is not None and prev_y is not None:
                cv2.line(canvas, (prev_x, prev_y), (x, y), draw_color, brush_size)

            prev_x, prev_y = x, y

        elif gesture == "ERASER":
            cv2.circle(frame, (x, y), brush_size + 12, (0, 0, 255), 2)

            if prev_x is not None and prev_y is not None:
                cv2.line(canvas, (prev_x, prev_y), (x, y), (0, 0, 0), brush_size + 20)

            prev_x, prev_y = x, y

        else:
            prev_x, prev_y = None, None

        if gesture == "COLOR" and last_gesture != "COLOR":
            current_color_index = (current_color_index + 1) % len(colors)
            print("Renk:", color_names[current_color_index])

        if gesture == "BRUSH" and last_gesture != "BRUSH":
            brush_size += 4

            if brush_size > 24:
                brush_size = 4

            print("Fırça:", brush_size)

        last_gesture = gesture

    else:
        prev_x, prev_y = None, None
        last_gesture = "NO HAND"

    output = cv2.add(frame, canvas)

    cv2.rectangle(output, (0, 0), (620, 190), (0, 0, 0), -1)

    cv2.putText(output, f"KOMUT: {gesture}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    cv2.putText(output, f"RENK: {color_names[current_color_index]}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, colors[current_color_index], 2)

    cv2.putText(output, f"FIRCA: {brush_size}", (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    cv2.putText(output, "Pinch=Ciz | Yumruk=Silgi | 2 Parmak=Renk | 3 Parmak=Firca",
                (20, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    cv2.imshow("Advanced Air Drawing", output)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("c"):
        canvas = np.zeros_like(frame)
        print("Temizlendi")

    if key == ord("s"):
        cv2.imwrite("advanced_drawing.png", canvas)
        print("Kaydedildi: advanced_drawing.png")

    if key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
detector.close()