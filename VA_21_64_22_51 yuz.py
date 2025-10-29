import numpy as np
import cv2
from keras.models import load_model
import base64
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Emotion labels
emotion_labels = ['Anger', 'Disgust', 'Fear', 'Happiness', 'Sadness', 'Surprise', 'Neutral']

# Load model
model = load_model('face_expression_model2.h5')


def decode_base64_and_predict(image_data):
    try:
        # Validate input
        if not image_data or len(image_data) < 100:
            logger.error("Empty or too short image data received")
            return "Invalid image data"

        # Extract base64 part if data URI is present
        if isinstance(image_data, str) and ',' in image_data:
            image_data = image_data.split(',')[1]

        # Decode base64
        try:
            img_bytes = base64.b64decode(image_data)
            if len(img_bytes) == 0:
                raise ValueError("Empty image after decoding")
        except Exception as e:
            logger.error(f"Base64 decoding failed: {str(e)}")
            return "Image decoding error"

        # Convert to numpy array
        nparr = np.frombuffer(img_bytes, np.uint8)
        if len(nparr) == 0:
            logger.error("Empty numpy array after conversion")
            return "Empty image data"

        # Decode image (use IMREAD_UNCHANGED to handle different formats)
        img = cv2.imdecode(nparr, cv2.IMREAD_UNCHANGED)
        if img is None:
            logger.error("OpenCV failed to decode image")
            return "Image decoding failed"

        # Convert to 3 channels if needed
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

        # Process image and predict
        return predict_emotion_from_image(img)

    except Exception as e:
        logger.error(f"Error in decode_base64_and_predict: {str(e)}")
        return "Processing error"


def predict_emotion_from_image(img):
    try:
        # Resize to model's expected input size
        img = cv2.resize(img, (48, 48))

        # Convert to float32 and normalize
        img = img.astype('float32') / 255.0

        # Add batch dimension
        img = np.expand_dims(img, axis=0)

        # Predict
        emotion_pred = model.predict(img)
        return emotion_labels[np.argmax(emotion_pred)]

    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        return "Prediction error"