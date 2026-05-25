# Smart Traffic Management System with PLC & YOLOv8

This repository contains an advanced, AI-powered vehicle detection and adaptive traffic signal control system.

## Key Features
- **YOLOv8x Detection & Classification**: Identifies 11 vehicle categories including sedans, SUVs, hatchbacks, buses, trucks, ambulances, motorcycles, and bicycles.
- **SAHI (Sliced Aided Hyper Inference)**: Optimized detection for small and distant vehicles using sliced multi-scale tiled inference.
- **CLAHE Image Enhancement**: Sharpens and enhances hazy/distant image portions to improve YOLO detection accuracy.
- **Ambulance Detection Heuristic**: Employs color and aspect ratio analysis to prioritize emergency vehicles.
- **Adaptive Signal Scheduling**: Proportional green time allocation using starvation prevention and recent release penalties.
- **Multi-Lane Streaming & Control**: Processes video uploads and camera streams concurrently using background threads.
- **Beautiful Dark Theme Dashboard**: Real-time polling and visualization of traffic state, manual overrides, and camera feeds.

## Tech Stack
- Flask Backend
- YOLOv8 (Ultralytics)
- OpenCV-Python
- HTML5, Vanilla CSS, and Modern JS

## Setup and Running
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Start Flask server:
   ```bash
   python app.py
   ```
