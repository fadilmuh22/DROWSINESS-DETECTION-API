import requests
import cv2
import numpy as np
import base64

# API endpoint
url = 'https://drowsiness-service-189935831356.asia-southeast2.run.app/detect-drowsiness'

# Read an image and convert to base64
image_path = 'drowsy 3.jpg'
with open(image_path, 'rb') as image_file:
    # Read the image file and encode it to base64
    encoded_string = base64.b64encode(image_file.read()).decode('utf-8')

# Prepare the data payload
payload = {
    'image': encoded_string
}

# Send POST request with JSON data
response = requests.post(url, json=payload)

# Print the response
print("Status Code:", response.status_code)

try:
    print("Response JSON:")
    print(response.json())
    
except requests.exceptions.JSONDecodeError:
    print("Response is not JSON:")
    print(response.text)
