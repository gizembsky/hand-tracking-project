import cv2
import numpy as np
import mediapipe as mp
import pytesseract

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
recognized_text = ""
last_gesture = ""
prediction_locked = False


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

    if index_open and middle_open and ring_open and pinky_open:
        return "STOP"

    if not index_open and not middle_open and not ring_open and not pinky_open:
        return "PREDICT"

    return "STOP"


def predict_text(canvas):
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)

    _, thresh = cv2.threshold(
        gray,
        50,
        255,
        cv2.THRESH_BINARY
    )

    resized = cv2.resize(
        thresh,
        None,
        fx=3,
        fy=3,
        interpolation=cv2.INTER_CUBIC
    )

    text = pytesseract.image_to_string(
        resized,
        config="--psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
    ).strip()

    return text


while True:
    success, frame = cap.read()

    if not success:
        print("Kamera okunamadi")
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
            prediction_locked = False

            cv2.circle(frame, (x, y), 12, (0, 255, 0), -1)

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
            cv2.circle(frame, (x, y), 12, (0, 0, 255), -1)
            prev_x, prev_y = None, None

        if gesture == "PREDICT" and last_gesture != "PREDICT":
            recognized_text = predict_text(canvas)
            prediction_locked = True
            print("Tahmin:", recognized_text)

        last_gesture = gesture

    else:
        prev_x, prev_y = None, None
        last_gesture = "NO HAND"

    output = cv2.add(frame, canvas)

    cv2.rectangle(output, (0, 0), (520, 170), (0, 0, 0), -1)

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
        "Pinch: CIZ | Acik el: DUR | Yumruk: TAHMIN",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    cv2.putText(
        output,
        "c: Temizle | q: Cikis",
        (20, 115),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    cv2.putText(
        output,
        f"Tahmin: {recognized_text}",
        (20, 150),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.imshow("Gesture AI Writing", output)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("c"):
        canvas = np.zeros_like(frame)
        recognized_text = ""
        prediction_locked = False
        print("Temizlendi")

    if key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
detector.close()