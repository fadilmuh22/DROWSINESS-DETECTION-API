# Gunakan base image Python resmi
FROM python:3.9-slim-bullseye

# Install system dependencies untuk OpenCV, dlib, dan curl
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libopenblas-dev \
    liblapack-dev \
    cmake \
    build-essential \
    bzip2 \
    curl && \
    rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Install dlib (membutuhkan cmake)
RUN pip install dlib

# Unduh shape predictor file
RUN curl -o shape_predictor_68_face_landmarks.dat \
    https://github.com/italojs/facial-landmarks-recognition/blob/master/shape_predictor_68_face_landmarks.dat

# Copy aplikasi
COPY app/ .

# Expose port
EXPOSE 5000

# Jalankan aplikasi
CMD ["python", "main.py"]
