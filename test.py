import requests
import cv2
import numpy as np

# API endpoint
url = 'http://127.0.0.1:5000/detect-drowsiness'

# Read an image (make sure you have an image to test)
image_path = 'drowsy 3.jpg'
with open(image_path, 'rb') as f:
    files = {'image': f}
    response = requests.post(url, files=files)

# Print the response
print("Status Code:", response.status_code)

try:
    print("Response JSON:")
    print(response.json())
    
except requests.exceptions.JSONDecodeError:
    print("Response is not JSON:")
    print(response.text)
