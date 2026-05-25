"""
count_routes.py — /api/counts/* endpoints
Allows external pushes of lane counts into the traffic controller.
"""

from flask import Blueprint, jsonify, request
from traffic_controller import get_lane_manager

count_bp = Blueprint('counts', __name__, url_prefix='/api/counts')


@count_bp.route('/update', methods=['POST'])
def update_counts():
    """
    POST {"L1": 5, "L2": 12, "L3": 3, "L4": 8}
    Pushes fresh YOLO counts into the lane manager.
    """
    data = request.get_json(silent=True) or {}
    if not data:
        return jsonify({'error': 'No count data provided'}), 400

    lm = get_lane_manager()
    lm.update(data)
    return jsonify({'success': True, 'updated': data})


@count_bp.route('/current', methods=['GET'])
def current_counts():
    """Returns the current lane counts stored in the controller."""
    lm = get_lane_manager()
    snapshot = lm.store.get_snapshot()
    return jsonify(snapshot)
