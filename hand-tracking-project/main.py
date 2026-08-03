import cv2
import numpy as np
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from ultralytics import YOLO

# -----------------------------------
# YOLO nesne modeli
# -----------------------------------
object_model = YOLO("yolov8n.pt")

# -----------------------------------
# MediaPipe el modeli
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

# -----------------------------------
# Parmak mesafesi
# -----------------------------------
def distance(p1, p2, w, h):

    x1 = int(p1.x * w)
    y1 = int(p1.y * h)

    x2 = int(p2.x * w)
    y2 = int(p2.y * h)

    return ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5

# -----------------------------------
# Ana döngü
# -----------------------------------
while True:

    success, frame = cap.read()

    if not success:
        print("Kamera okunamadi")
        break

    # Aynalama
    frame = cv2.flip(frame, 1)

    # Çizim katmanı
    if canvas is None:
        canvas = np.zeros_like(frame)

    h, w, _ = frame.shape

    # -----------------------------------
    # EL ALGILAMA
    # -----------------------------------
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    result = detector.detect(mp_image)

    drawing = False

    if result.hand_landmarks:

        hand_landmarks = result.hand_landmarks[0]

        # İşaret parmağı ucu
        index_tip = hand_landmarks[8]

        # Başparmak ucu
        thumb_tip = hand_landmarks[4]

        x = int(index_tip.x * w)
        y = int(index_tip.y * h)

        pinch_distance = distance(
            index_tip,
            thumb_tip,
            w,
            h
        )

        # Parmaklar yakınsa çiz
        if pinch_distance < 45:

            drawing = True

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
                    7
                )

            prev_x, prev_y = x, y

        else:

            drawing = False

            cv2.circle(
                frame,
                (x, y),
                12,
                (0, 0, 255),
                -1
            )

            prev_x, prev_y = None, None

    else:
        prev_x, prev_y = None, None

    # -----------------------------------
    # YOLO NESNE ALGILAMA
    # -----------------------------------
    yolo_results = object_model(
        frame,
        verbose=False
    )

    for r in yolo_results:

        for box in r.boxes:

            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)

            class_id = int(box.cls[0])

            confidence = float(box.conf[0])

            label = object_model.names[class_id]

            if confidence > 0.45:

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 180, 255),
                    2
                )

                cv2.putText(
                    frame,
                    f"{label} {confidence:.2f}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 180, 255),
                    2
                )

    # -----------------------------------
    # Çizimi görüntüyle birleştir
    # -----------------------------------
    output = cv2.add(frame, canvas)

    # -----------------------------------
    # Bilgi yazıları
    # -----------------------------------
    if drawing:

        cv2.putText(
            output,
            "CIZIM MODU",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

    else:

        cv2.putText(
            output,
            "BEKLEME MODU",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

    # -----------------------------------
    # Ekranda göster
    # -----------------------------------
    cv2.imshow(
        "AI Camera System",
        output
    )

    # -----------------------------------
    # Tuşlar
    # -----------------------------------
    key = cv2.waitKey(1) & 0xFF

    # Temizle
    if key == ord("c"):

        canvas = np.zeros_like(frame)

        print("Cizim temizlendi")

    # Kaydet
    if key == ord("s"):

        cv2.imwrite(
            "drawing.png",
            canvas
        )

        print("Kaydedildi")

    # Çık
    if key == ord("q"):
        break

# -----------------------------------
# Kapat
# -----------------------------------
cap.release()

cv2.destroyAllWindows()

detector.close()