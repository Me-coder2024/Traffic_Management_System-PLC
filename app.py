"""
Vehicle Detector Counter Application
=====================================
Flask backend with YOLOv8 for vehicle detection, counting, and 2-wheeler blurring.
Detects: Sedan, SUV, Hatchback, Van, Bus, Truck, Mini Truck, Auto-Rickshaw,
         Motorcycle, Bicycle, Ambulance
"""

import os
import uuid
import time
import json
import cv2
import numpy as np
import threading
from PIL import Image
from flask import Flask, request, jsonify, send_from_directory, render_template, Response
from flask_cors import CORS
from ultralytics import YOLO

app = Flask(__name__)
CORS(app)

# ─── Traffic Controller Blueprints ───────────────────────────────────────────
from api.signal_routes import signal_bp
from api.count_routes import count_bp
app.register_blueprint(signal_bp)
app.register_blueprint(count_bp)

# Configuration
UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'uploads')
RESULTS_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULTS_FOLDER, exist_ok=True)

ALLOWED_IMAGE_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'webp', 'avif', 'tiff'}
ALLOWED_VIDEO_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'wmv', 'flv'}

# Load YOLOv8x model (largest, most accurate)
print("[INFO] Loading YOLOv8x model...")
model = YOLO('yolov8x.pt')
try:
    # Dummy warmup to compile the model immediately after loading to save upload time
    dummy_frame = np.zeros((640, 640, 3), dtype=np.uint8)
    model(dummy_frame, verbose=False)
except Exception:
    pass
print("[INFO] Model loaded successfully!")

# COCO class IDs for vehicles
COCO_CAR = 2
COCO_MOTORCYCLE = 3
COCO_BICYCLE = 1
COCO_BUS = 5
COCO_TRUCK = 7

ALL_VEHICLE_CLASSES = {COCO_CAR, COCO_MOTORCYCLE, COCO_BICYCLE, COCO_BUS, COCO_TRUCK}

# Colors for bounding boxes (BGR format for OpenCV) — distinct per vehicle type
COLORS = {
    'Sedan':          (0, 200, 0),       # Green
    'SUV':            (0, 180, 60),      # Dark Green
    'Hatchback':      (80, 220, 80),     # Light Green
    'Van':            (0, 160, 120),     # Teal Green
    'Bus':            (200, 150, 0),     # Cyan-ish
    'Truck':          (180, 100, 0),     # Dark Blue
    'Mini Truck':     (200, 130, 50),    # Medium Blue
    'Auto-Rickshaw':  (0, 220, 220),     # Yellow
    'Motorcycle':     (0, 165, 255),     # Orange
    'Bicycle':        (0, 120, 255),     # Dark Orange
    'Ambulance':      (0, 0, 255),       # Red
    'Unknown':        (150, 150, 150),   # Gray
}

# Group categories for the summary count
CATEGORY_GROUPS = {
    '4-Wheeler':  ['Sedan', 'SUV', 'Hatchback', 'Van'],
    '2-Wheeler':  ['Motorcycle', 'Bicycle'],
    '3-Wheeler':  ['Auto-Rickshaw'],
    'Heavy':      ['Bus', 'Truck', 'Mini Truck'],
    'Emergency':  ['Ambulance'],
}

# ─── Ambulance Detection Heuristics ───────────────────────────────────────────

def analyze_ambulance_features(frame, x1, y1, x2, y2):
    """
    Analyze if a detected truck/bus is likely an ambulance using color and shape heuristics.
    Returns a confidence score (0.0 to 1.0).
    """
    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return 0.0

    score = 0.0

    # 1. White color dominance check
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # White: low saturation, high value
    lower_white = np.array([0, 0, 180])
    upper_white = np.array([180, 60, 255])
    white_mask = cv2.inRange(hsv, lower_white, upper_white)
    white_ratio = np.sum(white_mask > 0) / (roi.shape[0] * roi.shape[1])
    if white_ratio > 0.35:
        score += 0.3

    # 2. Red color presence (emergency markings)
    lower_red1 = np.array([0, 100, 100])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([160, 100, 100])
    upper_red2 = np.array([180, 255, 255])
    red_mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    red_mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    red_mask = red_mask1 | red_mask2
    red_ratio = np.sum(red_mask > 0) / (roi.shape[0] * roi.shape[1])
    if 0.02 < red_ratio < 0.25:
        score += 0.2

    # 3. Blue color presence (emergency lights)
    lower_blue = np.array([100, 100, 100])
    upper_blue = np.array([130, 255, 255])
    blue_mask = cv2.inRange(hsv, lower_blue, upper_blue)
    blue_ratio = np.sum(blue_mask > 0) / (roi.shape[0] * roi.shape[1])
    if 0.01 < blue_ratio < 0.20:
        score += 0.2

    # 4. Aspect ratio check (ambulances are typically elongated)
    w = x2 - x1
    h = y2 - y1
    aspect_ratio = w / max(h, 1)
    if 1.5 < aspect_ratio < 4.0:
        score += 0.15

    # 5. Size check (ambulances are medium-large vehicles)
    area = w * h
    frame_area = frame.shape[0] * frame.shape[1]
    area_ratio = area / frame_area
    if 0.02 < area_ratio < 0.4:
        score += 0.15

    return min(score, 1.0)


# ─── Image Enhancement ───────────────────────────────────────────────────────

def enhance_frame(frame):
    """
    Enhance image for better vehicle detection in hazy/distant areas.
    Uses CLAHE contrast enhancement + sharpening.
    """
    # Convert to LAB color space for CLAHE
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced_l = clahe.apply(l_channel)

    # Merge back
    enhanced_lab = cv2.merge([enhanced_l, a_channel, b_channel])
    enhanced = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)

    # Apply mild sharpening kernel
    sharpen_kernel = np.array([
        [0, -0.5, 0],
        [-0.5, 3, -0.5],
        [0, -0.5, 0]
    ])
    enhanced = cv2.filter2D(enhanced, -1, sharpen_kernel)

    return enhanced


# ─── SAHI Multi-Scale Tiled Inference ────────────────────────────────────────

def compute_iou(box1, box2):
    """Compute IoU between two boxes [x1, y1, x2, y2]."""
    xa = max(box1[0], box2[0])
    ya = max(box1[1], box2[1])
    xb = min(box1[2], box2[2])
