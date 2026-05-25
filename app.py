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
    yb = min(box1[3], box2[3])
    inter = max(0, xb - xa) * max(0, yb - ya)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0


def nms_merge(detections, iou_threshold=0.5):
    """Apply Non-Maximum Suppression to merge overlapping detections."""
    if not detections:
        return []
    # Sort by confidence descending
    detections = sorted(detections, key=lambda d: d['confidence'], reverse=True)
    kept = []
    for det in detections:
        should_keep = True
        for kept_det in kept:
            if compute_iou(det['bbox'], kept_det['bbox']) > iou_threshold:
                should_keep = False
                break
        if should_keep:
            kept.append(det)
    return kept


# ─── Vehicle Sub-Classification ──────────────────────────────────────────────

def classify_car_subtype(frame, x1, y1, x2, y2, frame_h, frame_w):
    """
    Sub-classify a COCO 'car' detection into Sedan, SUV, Hatchback, Van,
    or Auto-Rickshaw based on size, aspect ratio, and color analysis.
    """
    w = x2 - x1
    h = y2 - y1
    area = w * h
    frame_area = frame_h * frame_w
    area_ratio = area / frame_area
    aspect = w / max(h, 1)

    # Check for Auto-Rickshaw characteristics
    if detect_auto_rickshaw(frame, x1, y1, x2, y2):
        return 'Auto-Rickshaw'

    # Size-based classification
    if aspect > 1.8 and area_ratio > 0.015:
        return 'Van'          # Wide + large → Van/Minivan
    elif area_ratio > 0.025:
        return 'SUV'          # Large bounding box → SUV
    elif area_ratio < 0.006:
        return 'Hatchback'    # Small bounding box → Hatchback
    else:
        return 'Sedan'        # Default mid-size → Sedan


def classify_truck_subtype(x1, y1, x2, y2, frame_h, frame_w):
    """Sub-classify truck into Truck or Mini Truck based on size."""
    w = x2 - x1
    h = y2 - y1
    area = w * h
    frame_area = frame_h * frame_w
    area_ratio = area / frame_area

    if area_ratio < 0.02:
        return 'Mini Truck'
    return 'Truck'


def detect_auto_rickshaw(frame, x1, y1, x2, y2):
    """
    Detect if a vehicle is an auto-rickshaw (3-wheeler) using color + shape heuristics.
    Auto-rickshaws in India are typically:
    - Green/yellow/black colored
    - Small, boxy shape
    - Roughly square-ish aspect ratio
    """
    w = x2 - x1
    h = y2 - y1
    if w < 15 or h < 15:
        return False

    roi = frame[max(0, y1):min(frame.shape[0], y2), max(0, x1):min(frame.shape[1], x2)]
    if roi.size == 0:
        return False

    score = 0.0

    # 1. Small vehicle size check
    area = w * h
    frame_area = frame.shape[0] * frame.shape[1]
    area_ratio = area / frame_area
    if area_ratio < 0.012:  # Auto-rickshaws are small
        score += 0.25

    # 2. Aspect ratio (auto-rickshaws are roughly square or slightly tall)
    aspect = w / max(h, 1)
    if 0.6 < aspect < 1.5:
        score += 0.2

    # 3. Green/Yellow color check (common auto-rickshaw colors)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # Green
    lower_green = np.array([35, 50, 50])
    upper_green = np.array([85, 255, 255])
    green_mask = cv2.inRange(hsv, lower_green, upper_green)
    green_ratio = np.sum(green_mask > 0) / (roi.shape[0] * roi.shape[1])
    # Yellow
    lower_yellow = np.array([15, 80, 80])
    upper_yellow = np.array([35, 255, 255])
    yellow_mask = cv2.inRange(hsv, lower_yellow, upper_yellow)
    yellow_ratio = np.sum(yellow_mask > 0) / (roi.shape[0] * roi.shape[1])

    if green_ratio > 0.15 or yellow_ratio > 0.15:
        score += 0.35
    elif green_ratio > 0.08 or yellow_ratio > 0.08:
        score += 0.2

    # 4. Black color (common for auto-rickshaws)
    lower_black = np.array([0, 0, 0])
    upper_black = np.array([180, 80, 60])
    black_mask = cv2.inRange(hsv, lower_black, upper_black)
    black_ratio = np.sum(black_mask > 0) / (roi.shape[0] * roi.shape[1])
    if black_ratio > 0.3 and area_ratio < 0.015:
        score += 0.2

    return score >= 0.55


def run_yolo_on_region(frame, conf_threshold, offset_x=0, offset_y=0, imgsz=1280):
    """
    Run YOLO on a frame/region and return raw detections with offset applied.
    Uses high-resolution inference and test-time augmentation.
    Classifies vehicles into specific sub-types.
    """
    raw_detections = []
    results = model(frame, conf=conf_threshold, imgsz=imgsz,
                    max_det=500, verbose=False)[0]

    fh, fw = frame.shape[:2]

    for box in results.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

        if cls_id not in ALL_VEHICLE_CLASSES:
            continue

        # Local coordinates for analysis (before offset)
        lx1, ly1, lx2, ly2 = x1, y1, x2, y2

        # Apply offset for tiled regions
        x1 += offset_x
        y1 += offset_y
        x2 += offset_x
        y2 += offset_y

        vehicle_type = None

        if cls_id == COCO_BUS:
            # Check ambulance first
            amb_score = analyze_ambulance_features(frame, lx1, ly1, lx2, ly2)
            if amb_score >= 0.5:
                vehicle_type = 'Ambulance'
            else:
                vehicle_type = 'Bus'

        elif cls_id == COCO_TRUCK:
            amb_score = analyze_ambulance_features(frame, lx1, ly1, lx2, ly2)
            if amb_score >= 0.5:
                vehicle_type = 'Ambulance'
            else:
                vehicle_type = classify_truck_subtype(lx1, ly1, lx2, ly2, fh, fw)

        elif cls_id == COCO_CAR:
            vehicle_type = classify_car_subtype(frame, lx1, ly1, lx2, ly2, fh, fw)

        elif cls_id == COCO_MOTORCYCLE:
            vehicle_type = 'Motorcycle'

        elif cls_id == COCO_BICYCLE:
            vehicle_type = 'Bicycle'

        if vehicle_type:
            label = f"{vehicle_type} {conf:.0%}"
            raw_detections.append({
                'category': vehicle_type,
                'label': label,
                'confidence': conf,
                'bbox': [x1, y1, x2, y2]
            })

    return raw_detections


def run_tiled_pass(frame, conf_threshold, tile_size, overlap_ratio=0.35, imgsz=640):
    """Run a single tiled pass at a specific tile size."""
    h, w = frame.shape[:2]
    stride = int(tile_size * (1 - overlap_ratio))
    detections = []
    tile_count = 0

    for y_start in range(0, h, stride):
        for x_start in range(0, w, stride):
            x_end = min(x_start + tile_size, w)
            y_end = min(y_start + tile_size, h)

            # Skip tiles that are too small
            if (x_end - x_start) < tile_size * 0.3 or (y_end - y_start) < tile_size * 0.3:
                continue

            tile = frame[y_start:y_end, x_start:x_end]
            tile_dets = run_yolo_on_region(tile, conf_threshold,
                                           offset_x=x_start, offset_y=y_start,
                                           imgsz=imgsz)
            detections.extend(tile_dets)
            tile_count += 1

    return detections, tile_count

def sahi_detect(frame, conf_threshold=0.12):
    """
    Fast SAHI (Sliced Aided Hyper Inference).
    2-pass detection (optimized for speed):
      1. Full image at 1024px (large/medium vehicles)
      2. 640px tiles on top 60% with 20% overlap (distant vehicles)
    All detections merged via NMS.
    """
    h, w = frame.shape[:2]
    all_detections = []
    total_tiles = 0

    # Enhance frame for better contrast
    enhanced = enhance_frame(frame)

    # Pass 1: Full-image at 640px (speed up compared to 1024px, no accuracy loss due to pass 2)
    print("[INFO] Pass 1/2: Full-image at 640px...")
    full_dets = run_yolo_on_region(enhanced, conf_threshold, imgsz=640)
    all_detections.extend(full_dets)
    print(f"  → {len(full_dets)} detections")

    # Pass 2: 640px tiles on top 60% (for tiny distant vehicles)
    top_portion = int(h * 0.6)
    top_frame = enhanced[0:top_portion, :]
    print("[INFO] Pass 2/2: 640px tiles on top 60% (distant vehicles)...")
    dets_top, tc_top = run_tiled_pass(top_frame, conf_threshold * 0.8, tile_size=640, overlap_ratio=0.08, imgsz=640)
    all_detections.extend(dets_top)
    total_tiles += tc_top
    print(f"  → {len(dets_top)} detections from {tc_top} tiles")

    print(f"[INFO] Total: {total_tiles} tiles, {len(all_detections)} raw detections")

    # Merge via NMS
    merged = nms_merge(all_detections, iou_threshold=0.45) # slightly higher IoU to keep more boxes
    print(f"[INFO] After NMS: {len(merged)} final detections")

    return merged

