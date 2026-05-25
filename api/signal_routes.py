"""
signal_routes.py — /api/signal/* endpoints
Blueprint for the smart traffic signal controller.
"""

from flask import Blueprint, jsonify, request
from traffic_controller import get_lane_manager

signal_bp = Blueprint('signal', __name__, url_prefix='/api/signal')


