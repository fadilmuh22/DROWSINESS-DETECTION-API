import cv2
import dlib
from scipy.spatial import distance
from imutils import face_utils
import numpy as np
import time

class DrowsinessDetector:
    def __init__(self):
        # Inisialisasi face detector dan landmark predictor
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_alt2.xml')
        self.predictor = dlib.shape_predictor('shape_predictor_68_face_landmarks.dat')
        
        # Threshold
        self.eye_ratio_threshold = 0.2
        self.mouth_ratio_threshold = 0.7
        
        # Counter untuk deteksi berkelanjutan
        self.eye_drowsy_counter = 0
        self.yawn_counter = 0
        self.frame_threshold = 5  # Jumlah frame berturut-turut untuk konfirmasi
        
        # Status deteksi
        self.eye_drowsy_detected = False
        self.yawn_detected = False
        
        # Waktu terakhir alert
        self.last_eye_drowsy_alert = 0
        self.last_yawn_alert = 0
        self.alert_cooldown = 3.0  # Cooldown 3 detik antara alert

    def eye_aspect_ratio(self, eye):
        A = distance.euclidean(eye[1], eye[5])
        B = distance.euclidean(eye[2], eye[4])
        C = distance.euclidean(eye[0], eye[3])
        ear = (A + B) / (2.0 * C)
        return ear

    def mouth_aspect_ratio(self, mouth):
        A = distance.euclidean(mouth[3], mouth[9]) 
        B = distance.euclidean(mouth[2], mouth[10])
        C = distance.euclidean(mouth[4], mouth[8])
        D = distance.euclidean(mouth[0], mouth[6])
        mar = (A + B + C) / (3.0 * D)
        return mar

    def detect_drowsiness(self, frame):
        current_time = time.time()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Deteksi wajah
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=7, minSize=(30, 30))
        
        results = []
        alerts = []
        
        if len(faces) == 0:
            self.eye_drowsy_counter = 0
            self.yawn_counter = 0
            return [], []
        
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
            
            # Deteksi kantuk
            is_eye_drowsy = average_eye_ratio < self.eye_ratio_threshold
            is_yawning = mouth_ratio > self.mouth_ratio_threshold

            # Update counter dan generate alert untuk kantuk
            if is_eye_drowsy:
                self.eye_drowsy_counter += 1
                if self.eye_drowsy_counter >= self.frame_threshold:
                    if current_time - self.last_eye_drowsy_alert > self.alert_cooldown:
                        alerts.append({
                            'type': 'eye drowsiness',
                            'message': 'EYE DROWSINESS DETECTED!',
                            'timestamp': float(current_time)  # Convert to float if needed
                        })
                        self.last_eye_drowsy_alert = current_time
            else:
                self.eye_drowsy_counter = 0

            # Update counter dan generate alert untuk menguap
            if is_yawning:
                self.yawn_counter += 1
                if self.yawn_counter >= self.frame_threshold:
                    if current_time - self.last_yawn_alert > self.alert_cooldown:
                        alerts.append({
                            'type': 'yawning',
                            'message': 'YAWN DETECTED!',
                            'timestamp': float(current_time)
                        })
                        self.last_yawn_alert = current_time
            else:
                self.yawn_counter = 0
            
            results.append({
                'face_location': {
                    'x': int(x), 
                    'y': int(y), 
                    'width': int(width), 
                    'height': int(height)
                },
                'eye_aspect_ratio': float(average_eye_ratio),
                'mouth_aspect_ratio': float(mouth_ratio),
                'is_eye_drowsy': bool(is_eye_drowsy),
                'is_yawning': bool(is_yawning),
                'eye_drowsy_counter': int(self.eye_drowsy_counter),
                'yawn_counter': int(self.yawn_counter)
            })
      
        return results, alerts
