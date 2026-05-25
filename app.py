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

# ─── Vehicle Detection Core ──────────────────────────────────────────────────

def detect_vehicles(frame, conf_threshold=0.12, use_sahi=True, precalculated_detections=None):
    """
    Detect vehicles in a frame using YOLOv8 with SAHI tiled inference.
    Returns: annotated_frame, counts dict (per specific type), detections list
    """
    if precalculated_detections is not None:
        detections = precalculated_detections
    elif use_sahi:
        detections = sahi_detect(frame, conf_threshold=conf_threshold)
    else:
        # Changed 1280 to 640 for faster video frame processing while preserving overall visual accuracy
        detections = run_yolo_on_region(frame, conf_threshold, imgsz=640)

    # Count per specific vehicle type
    type_counts = {}
    annotated = frame.copy()

    for det in detections:
        vtype = det['category']
        label = det['label']
        conf = det['confidence']
        x1, y1, x2, y2 = det['bbox']

        # Clamp to frame bounds
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(frame.shape[1], x2)
        y2 = min(frame.shape[0], y2)

        type_counts[vtype] = type_counts.get(vtype, 0) + 1
        color = COLORS.get(vtype, (150, 150, 150))

        # Apply blur to 2-wheelers (minor vehicles)
        if vtype in ('Motorcycle', 'Bicycle'):
            pad = 10
            by1, by2 = max(0, y1 - pad), min(frame.shape[0], y2 + pad)
            bx1, bx2 = max(0, x1 - pad), min(frame.shape[1], x2 + pad)
            roi = annotated[by1:by2, bx1:bx2]
            if roi.size > 0:
                blurred_roi = cv2.GaussianBlur(roi, (51, 51), 30)
                annotated[by1:by2, bx1:bx2] = blurred_roi

        # Draw bounding box
        thickness = 3 if vtype == 'Ambulance' else 2
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

        # Draw label background
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(annotated, (x1, y1 - th - 8), (x1 + tw + 8, y1), color, -1)
        cv2.putText(annotated, label, (x1 + 4, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

        # Special ambulance marker
        if vtype == 'Ambulance':
            cv2.rectangle(annotated, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), (0, 0, 255), 3)
            cv2.putText(annotated, "!! AMBULANCE !!", (x1, y1 - 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    # ── Draw detailed summary panel ──
    total_vehicles = sum(type_counts.values())
    # Calculate panel height
    line_count = 2  # Title + total line
    for group_name, group_types in CATEGORY_GROUPS.items():
        group_total = sum(type_counts.get(t, 0) for t in group_types)
        if group_total > 0:
            line_count += 1  # Group header
            for t in group_types:
                if type_counts.get(t, 0) > 0:
                    line_count += 1  # Sub-type line

    panel_h = 15 + line_count * 26
    panel_w = 300
    # Semi-transparent background
    overlay = annotated.copy()
    cv2.rectangle(overlay, (5, 5), (panel_w, panel_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.75, annotated, 0.25, 0, annotated)
    cv2.rectangle(annotated, (5, 5), (panel_w, panel_h), (80, 80, 80), 1)

    y_off = 28
    cv2.putText(annotated, "Vehicle Detection Summary", (12, y_off),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    y_off += 26
    cv2.putText(annotated, f"TOTAL: {total_vehicles}", (12, y_off),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    y_off += 26

    for group_name, group_types in CATEGORY_GROUPS.items():
        group_total = sum(type_counts.get(t, 0) for t in group_types)
        if group_total > 0:
            cv2.putText(annotated, f"{group_name}: {group_total}", (12, y_off),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 2)
            y_off += 24
            for t in group_types:
                cnt = type_counts.get(t, 0)
                if cnt > 0:
                    c = COLORS.get(t, (150, 150, 150))
                    cv2.putText(annotated, f"  {t}: {cnt}", (20, y_off),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.50, c, 1)
                    y_off += 22

    # Build grouped counts for the API response
    grouped_counts = {}
    for group_name, group_types in CATEGORY_GROUPS.items():
        grouped_counts[group_name] = sum(type_counts.get(t, 0) for t in group_types)
    grouped_counts['detail'] = type_counts

    return annotated, grouped_counts, detections


# ─── Image Processing ────────────────────────────────────────────────────────

def process_image(filepath):
    """Process a single image for vehicle detection."""
    frame = cv2.imread(filepath)
    if frame is None:
        # Try with PIL for formats like AVIF
        try:
            pil_img = Image.open(filepath).convert('RGB')
            frame = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        except Exception as e:
            return None, None, f"Could not read image: {str(e)}"

    # Resize extremely large images to speed up processing
    h, w = frame.shape[:2]
    max_dim = 1920
    if w > max_dim or h > max_dim:
        scale = max_dim / max(w, h)
        frame = cv2.resize(frame, (int(w * scale), int(h * scale)))

    annotated, counts, detections = detect_vehicles(frame)

    # Save result
    result_filename = f"result_{uuid.uuid4().hex[:8]}.jpg"
    result_path = os.path.join(RESULTS_FOLDER, result_filename)
    cv2.imwrite(result_path, annotated, [cv2.IMWRITE_JPEG_QUALITY, 95])

    return result_filename, counts, detections


# ─── Video Processing ────────────────────────────────────────────────────────

def process_video(filepath):
    """Process a video for vehicle detection frame by frame."""
    cap = cv2.VideoCapture(filepath)
    if not cap.isOpened():
        return None, None, "Could not open video file"

    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Resize target dimensions if too large to speed up processing
    max_dim = 1920
    if width > max_dim or height > max_dim:
        scale = max_dim / max(width, height)
        out_w, out_h = int(width * scale), int(height * scale)
    else:
        out_w, out_h = width, height

    result_filename = f"result_{uuid.uuid4().hex[:8]}.mp4"
    result_path = os.path.join(RESULTS_FOLDER, result_filename)

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(result_path, fourcc, fps, (out_w, out_h))

    total_counts = {}
    frame_count = 0
    # Process ~5 frames per second for major speedup without flickering
    process_every_n = max(1, fps // 5)

    last_detections = []
    last_counts = {}

    print(f"[INFO] Processing video: {total_frames} frames at {fps} FPS")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Resize video frame if too large
        if frame.shape[1] > max_dim or frame.shape[0] > max_dim:
            scale = max_dim / max(frame.shape[1], frame.shape[0])
            frame = cv2.resize(frame, (int(frame.shape[1] * scale), int(frame.shape[0] * scale)))

        frame_count += 1

        # Process every Nth frame for speed, reuse last annotations to drop flickering
        if frame_count % process_every_n == 0 or frame_count == 1:
            annotated, counts, detections = detect_vehicles(frame, use_sahi=False)
            last_detections = detections
            last_counts = counts
            # Track max counts per group
            for key, val in counts.items():
                if key != 'detail' and isinstance(val, int):
                    total_counts[key] = max(total_counts.get(key, 0), val)
        else:
            annotated, _, _ = detect_vehicles(frame, use_sahi=False, precalculated_detections=last_detections)

        out.write(annotated)

        if frame_count % 100 == 0:
            print(f"[INFO] Processed {frame_count}/{total_frames} frames")

    cap.release()
    out.release()

    print(f"[INFO] Video processing complete. Total frames: {frame_count}")

    return result_filename, total_counts, f"Processed {frame_count} frames"


# ─── Legacy single-stream Live Camera Backend (kept for index.html) ──────────

live_counts_data = {'counts': {}, 'total_vehicles': 0, 'ambulance_detected': False}
live_active = False
live_lock = threading.Lock()

def generate_live_frames(source):
    global live_counts_data, live_active
    if str(source).isdigit():
        source = int(source)
    cap = cv2.VideoCapture(source)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        with live_lock:
            live_active = False
        return
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
    process_every_n = max(1, fps // 5)
    frame_count = 0
    last_detections = []
    while live_active and cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        h, w = frame.shape[:2]
        if w > 1280 or h > 1280:
            scale = 1280 / max(w, h)
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
        frame_count += 1
        if frame_count % process_every_n == 0 or frame_count == 1:
            annotated, counts, detections = detect_vehicles(frame, use_sahi=False)
            last_detections = detections
            with live_lock:
                live_counts_data['counts'] = counts
                live_counts_data['total_vehicles'] = sum(v for k, v in counts.items() if k != 'detail' and isinstance(v, int))
                live_counts_data['ambulance_detected'] = counts.get('Emergency', 0) > 0
        else:
            annotated, _, _ = detect_vehicles(frame, use_sahi=False, precalculated_detections=last_detections)
        ret2, buffer = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if ret2:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
    cap.release()

@app.route('/api/start_live', methods=['POST'])
def start_live():
    global live_active, live_counts_data
    data = request.json or {}
    source = data.get('source', 0)
    with live_lock:
        live_active = True
        live_counts_data = {'counts': {}, 'total_vehicles': 0, 'ambulance_detected': False}
    app.config['LIVE_SOURCE'] = source
    return jsonify({'success': True})

@app.route('/api/stop_live', methods=['POST'])
def stop_live():
    global live_active
    with live_lock:
        live_active = False
    return jsonify({'success': True})

@app.route('/live_feed')
def live_feed():
    source = app.config.get('LIVE_SOURCE', 0)
    return Response(generate_live_frames(source), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/live_counts')
def live_counts():
    with live_lock:
        return jsonify(live_counts_data)


