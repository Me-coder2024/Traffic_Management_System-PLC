"""
count_routes.py — /api/counts/* endpoints
Allows external pushes of lane counts into the traffic controller.
"""

from flask import Blueprint, jsonify, request
from traffic_controller import get_lane_manager

count_bp = Blueprint('counts', __name__, url_prefix='/api/counts')


