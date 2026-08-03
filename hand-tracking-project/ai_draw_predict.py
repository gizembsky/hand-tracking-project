import cv2
import numpy as np
import mediapipe as mp

from PIL import Image
from transformers import pipeline

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# -----------------------------------
# AI görüntü sınıflandırma modeli
# -----------------------------------
classifier = pipeline(
    "image-classification",
    model="google/vit-base-patch16-224"
)

# -----------------------------------
# MediaPipe
# -----------------------------------
model_path = "hand_landmarker.task"

base_options = python.BaseOptions(
    model_asset_path=model_path
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1
)

detector = vision.HandLandmarker.create_from_options(options)

# -----------------------------------
# Kamera
# -----------------------------------
cap = cv2.VideoCapture(0)

canvas = None
prev_x, prev_y = None, None

prediction = "YOK"


# -----------------------------------
# Yardımcılar
# -----------------------------------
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

    index_open = finger_is_open(
        hand_landmarks[8],
        hand_landmarks[6]
    )

    middle_open = finger_is_open(
        hand_landmarks[12],
        hand_landmarks[10]
    )

    ring_open = finger_is_open(
        hand_landmarks[16],
        hand_landmarks[14]
    )

    pinky_open = finger_is_open(
        hand_landmarks[20],
        hand_landmarks[18]
    )

    pinch = distance(
        thumb_tip,
        index_tip,
        w,
        h
    ) < 45

    # Çizim
    if pinch:
        return "DRAW"

    # Açık el
    if index_open and middle_open and ring_open and pinky_open:
        return "STOP"

    # Yumruk
    if not index_open and not middle_open and not ring_open and not pinky_open:
        return "PREDICT"

    return "STOP"


# -----------------------------------
# Çizimi AI'a gönder
# -----------------------------------
def predict_drawing(canvas):

    gray = cv2.cvtColor(
        canvas,
        cv2.COLOR_BGR2GRAY
    )

    _, thresh = cv2.threshold(
        gray,
        50,
        255,
        cv2.THRESH_BINARY
    )

    resized = cv2.resize(
        thresh,
        (224, 224)
    )

    pil_image = Image.fromarray(resized)

    results = classifier(pil_image)

    return results[0]["label"]


# -----------------------------------
# Ana döngü
# -----------------------------------
last_gesture = ""

while True:

    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    if canvas is None:
        canvas = np.zeros_like(frame)

    h, w, _ = frame.shape

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    result = detector.detect(mp_image)

    gesture = "NO HAND"

    if result.hand_landmarks:

        hand_landmarks = result.hand_landmarks[0]

        gesture = detect_gesture(
            hand_landmarks,
            w,
            h
        )

        index_tip = hand_landmarks[8]

        x, y = get_point(
            index_tip,
            w,
            h
        )

        # Çizim modu
        if gesture == "DRAW":

            cv2.circle(
                frame,
                (x, y),
                12,
                (0, 255, 0),
                -1
            )

            if prev_x is not None and prev_y is not None:

                cv2.line(
                    canvas,
                    (prev_x, prev_y),
                    (x, y),
                    (255, 255, 255),
                    8
                )

            prev_x, prev_y = x, y

        else:
            prev_x, prev_y = None, None

        # Yumruk -> tahmin
        if gesture == "PREDICT" and last_gesture != "PREDICT":

            prediction = predict_drawing(canvas)

            print("Tahmin:", prediction)

        last_gesture = gesture

    else:
        prev_x, prev_y = None, None

    # Çizimi ekrana ekle
    output = cv2.add(frame, canvas)

    # Panel
    cv2.rectangle(
        output,
        (0, 0),
        (700, 180),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        output,
        f"KOMUT: {gesture}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 255),
        2
    )

    cv2.putText(
        output,
        f"TAHMIN: {prediction}",
        (20, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.putText(
        output,
        "Pinch=Ciz | Acik El=Dur | Yumruk=Tahmin",
        (20, 140),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.imshow(
        "AI Drawing Predictor",
        output
    )

    key = cv2.waitKey(1) & 0xFF

    if key == ord("c"):
        canvas = np.zeros_like(frame)
        prediction = "TEMIZLENDI"

    if key == ord("q"):
        break

cap.release()

cv2.destroyAllWindows()

detector.close()