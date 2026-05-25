"""
signal_routes.py — /api/signal/* endpoints
Blueprint for the smart traffic signal controller.
"""

from flask import Blueprint, jsonify, request
from traffic_controller import get_lane_manager

signal_bp = Blueprint('signal', __name__, url_prefix='/api/signal')


@signal_bp.route('/decision', methods=['GET', 'POST'])
def decision():
    """
    GET  — returns the next release decision based on current counts.
    POST — optionally accepts {"counts": {"L1":n,"L2":n,"L3":n,"L4":n}}
           to push fresh counts before deciding.
    """
    lm = get_lane_manager()

    if request.method == 'POST':
        data = request.get_json(silent=True) or {}
        counts = data.get('counts')
        if counts:
            lm.update(counts)

    result = lm.decide()
    return jsonify(result)


@signal_bp.route('/state', methods=['GET'])
def state():
    """Returns the last decision without triggering a new one."""
    lm = get_lane_manager()
    last = lm.get_last_decision()
    if not last:
        return jsonify({'message': 'No decision made yet'}), 204
    return jsonify(last)


@signal_bp.route('/reset', methods=['POST'])
def reset():
    """Reset all lane state (useful for testing)."""
    get_lane_manager().reset()
    return jsonify({'success': True, 'message': 'Lane state reset'})
