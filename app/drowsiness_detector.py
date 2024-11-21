import cv2
import dlib
from scipy.spatial import distance
from imutils import face_utils
import numpy as np
import json

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)

class DrowsinessDetector:
    def __init__(self):
        # Inisialisasi face detector dan landmark predictor
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_alt2.xml')
        self.predictor = dlib.shape_predictor('/app/shape_predictor_68_face_landmarks.dat')
        
        # Threshold
        self.eye_ratio_threshold = 0.2
        self.mouth_ratio_threshold = 0.7

    def eye_aspect_ratio(self, eye):
        A = distance.euclidean(eye[1], eye[5])
        B = distance.euclidean(eye[2], eye[4])
        C = distance.euclidean(eye[0], eye[3])
        ear = (A + B) / (2.0 * C)
        return float(ear)  # Explicitly convert to float

    def mouth_aspect_ratio(self, mouth):
        A = distance.euclidean(mouth[3], mouth[9]) 
        B = distance.euclidean(mouth[2], mouth[10])
        C = distance.euclidean(mouth[4], mouth[8])
        D = distance.euclidean(mouth[0], mouth[6])
        mar = (A + B + C) / (3.0 * D)
        return float(mar)  # Explicitly convert to float

    def detect_drowsiness(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Deteksi wajah
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=7, minSize=(30, 30))
        
        results = []
        for (x, y, width, height) in faces:
            # Konversi ke rectangle dlib
            rect = dlib.rectangle(x, y, x + width, y + height)
            
            # Deteksi landmark
            shape = self.predictor(gray, rect)
            shape = face_utils.shape_to_np(shape)
            
            # Ekstrak koordinat mata dan mulut
            left_eye = shape[36:42]
            right_eye = shape[42:48]
            mouth = shape[48:68]
            
            # Hitung rasio mata dan mulut
            left_eye_ratio = self.eye_aspect_ratio(left_eye)
            right_eye_ratio = self.eye_aspect_ratio(right_eye)
            average_eye_ratio = (left_eye_ratio + right_eye_ratio) / 2.0
            mouth_ratio = self.mouth_aspect_ratio(mouth)
            
            # Tentukan status kantuk
            is_drowsy = bool(average_eye_ratio < self.eye_ratio_threshold)
            is_yawning = bool(mouth_ratio > self.mouth_ratio_threshold)
            
            results.append({
                'face_location': {'x': int(x), 'y': int(y), 'width': int(width), 'height': int(height)},
                'eye_aspect_ratio': float(average_eye_ratio),
                'mouth_aspect_ratio': float(mouth_ratio),
                'is_drowsy': is_drowsy,
                'is_yawning': is_yawning
            })
        
        return results