import cv2
import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification


# ============================================================
# 1. LOAD EMOTION MODEL
# ============================================================

MODEL_PATH = "models/emotion_model"

print("Loading emotion model...")

processor = AutoImageProcessor.from_pretrained(MODEL_PATH)
model = AutoModelForImageClassification.from_pretrained(MODEL_PATH)

model.eval()

print("Emotion model loaded successfully!")
print("Emotion labels:", model.config.id2label)


# ============================================================
# 2. GAMMA CORRECTION
# ============================================================

def gamma_correction(image, gamma=0.6):

    normalized = image / 255.0

    corrected = np.power(normalized, gamma)

    return np.uint8(corrected * 255)


# ============================================================
# 3. CAMERA
# ============================================================

cap = cv2.VideoCapture(0)

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)


if not cap.isOpened():

    print("Could not open camera")

    exit()


# ============================================================
# 4. MAIN LOOP
# ============================================================

while True:

    ret, frame = cap.read()

    if not ret:

        print("Could not read frame")

        break


    # --------------------------------------------------------
    # ORIGINAL IMAGE BRIGHTNESS
    # --------------------------------------------------------

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    brightness = gray.mean()


    # --------------------------------------------------------
    # CLAHE ENHANCEMENT
    # --------------------------------------------------------

    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)

    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    l = clahe.apply(l)

    enhanced = cv2.merge((l, a, b))

    enhanced = cv2.cvtColor(
        enhanced,
        cv2.COLOR_LAB2BGR
    )


    # --------------------------------------------------------
    # GAMMA ENHANCEMENT
    # --------------------------------------------------------

    gamma_enhanced = gamma_correction(
        enhanced,
        0.6
    )


    # --------------------------------------------------------
    # FACE DETECTION
    # --------------------------------------------------------

    face_gray = cv2.cvtColor(
        gamma_enhanced,
        cv2.COLOR_BGR2GRAY
    )


    faces = face_cascade.detectMultiScale(
        face_gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 60)
    )


    # --------------------------------------------------------
    # EMOTION DETECTION
    # --------------------------------------------------------

    for (x, y, w, h) in faces:

        # Extract face
        face = gamma_enhanced[y:y+h, x:x+w]

        # Resize face
        face_resized = cv2.resize(
            face,
            (224, 224)
        )

        # Convert OpenCV BGR → RGB
        face_rgb = cv2.cvtColor(
            face_resized,
            cv2.COLOR_BGR2RGB
        )


        # Prepare image for Transformer model
        inputs = processor(
            images=face_rgb,
            return_tensors="pt"
        )


        # Run model
        with torch.no_grad():

            outputs = model(**inputs)

            probabilities = torch.softmax(
                outputs.logits,
                dim=1
            )

            confidence, predicted_class = torch.max(
                probabilities,
                dim=1
            )


        # Get emotion name
        emotion = model.config.id2label[
            predicted_class.item()
        ]

        confidence_value = confidence.item() * 100


        # ----------------------------------------------------
        # DRAW FACE RECTANGLE
        # ----------------------------------------------------

        cv2.rectangle(
            gamma_enhanced,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )


        # ----------------------------------------------------
        # DISPLAY EMOTION
        # ----------------------------------------------------

        emotion_text = (
            f"{emotion.upper()} "
            f"{confidence_value:.1f}%"
        )

        cv2.putText(
            gamma_enhanced,
            emotion_text,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )


        # ----------------------------------------------------
        # DISPLAY FACE
        # ----------------------------------------------------

        cv2.imshow(
            "Detected Face",
            face_resized
        )


    # ========================================================
    # LIGHT LEVEL
    # ========================================================

    light_percentage = (
        brightness / 255
    ) * 100


    if brightness < 50:

        status = "DARK"

    else:

        status = "NORMAL"


    # ========================================================
    # DISPLAY INFORMATION
    # ========================================================

    cv2.putText(
        gamma_enhanced,
        f"Brightness: {brightness:.1f}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )


    cv2.putText(
        gamma_enhanced,
        f"Light Level: {light_percentage:.1f}%",
        (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )


    cv2.putText(
        gamma_enhanced,
        f"Environment: {status}",
        (20, 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )


    # ========================================================
    # SHOW WINDOWS
    # ========================================================

    cv2.imshow(
        "DarkMood - Camera Test",
        frame
    )

    cv2.imshow(
        "DarkMood - Enhanced",
        enhanced
    )

    cv2.imshow(
        "DarkMood - Gamma Enhanced",
        gamma_enhanced
    )


    # ========================================================
    # QUIT
    # ========================================================

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):

        break


# ============================================================
# CLEANUP
# ============================================================

cap.release()

cv2.destroyAllWindows()

#.\ai_env\Scripts\Activate.ps1
#python main.py
