"""
===========================================================================
MQTT PUBLISHER MODULE - Traffic Controller Signal State Publishing
===========================================================================

This module handles MQTT communication for the Adaptive Traffic Controller.
It publishes PLC signal states to a Mosquitto broker without interfering with
the traffic control logic.

Features:
- Non-blocking MQTT operations
- Graceful failure handling (traffic control continues if MQTT fails)
- Debug logging to console
- JSON-formatted payload for PLC outputs

"""

import json
import paho.mqtt.client as mqtt
from typing import Dict, Optional


# ========================================================================
# MQTT CONFIGURATION
# ========================================================================

MQTT_BROKER_HOST = "localhost"
MQTT_BROKER_PORT = 1883
MQTT_TOPIC = "traffic/plc_outputs"
MQTT_CLIENT_ID = "traffic_controller_v9.0"
MQTT_KEEPALIVE = 60
MQTT_QOS = 1


# ========================================================================
# GLOBAL CLIENT INSTANCE
# ========================================================================

_mqtt_client: Optional[mqtt.Client] = None
_is_connected: bool = False


# ========================================================================
# CALLBACK FUNCTIONS
# ========================================================================

def _on_connect(client, userdata, flags, rc):
    """Callback for when the client connects to the broker."""
    global _is_connected
    if rc == 0:
        _is_connected = True
        print("[MQTT] Connected to broker")
    else:
        _is_connected = False
        print(f"[MQTT] Connection failed with code {rc}")


def _on_disconnect(client, userdata, rc):
    """Callback for when the client disconnects from the broker."""
    global _is_connected
    _is_connected = False
    if rc != 0:
        print(f"[MQTT] Unexpected disconnection (code {rc})")


def _on_publish(client, userdata, mid):
    """Callback for when a message is published."""
    pass  # Silent on success to avoid console spam


# ========================================================================
# PUBLIC API
# ========================================================================

def connect_mqtt() -> bool:
    """
    Connect to the MQTT broker.
    
    Returns:
        bool: True if connection initiated successfully, False otherwise.
              Note: Actual connection is asynchronous; check _is_connected later.
    """
    global _mqtt_client, _is_connected
    
    try:
        _mqtt_client = mqtt.Client(client_id=MQTT_CLIENT_ID)
        _mqtt_client.on_connect = _on_connect
        _mqtt_client.on_disconnect = _on_disconnect
        _mqtt_client.on_publish = _on_publish
        
        _mqtt_client.connect(MQTT_BROKER_HOST, MQTT_BROKER_PORT, MQTT_KEEPALIVE)
        _mqtt_client.loop_start()  # Non-blocking event loop
        
        print(f"[MQTT] Connecting to {MQTT_BROKER_HOST}:{MQTT_BROKER_PORT}...")
        return True
    except Exception as e:
        print(f"[MQTT] Connection error: {e}")
        _is_connected = False
        return False


def publish_signal_state(plc_data: Dict[str, int]) -> bool:
    """
    Publish the current PLC signal state to the MQTT broker.
    
    Args:
        plc_data: Dictionary with signal states.
                 Example: {"L1_R": 1, "L1_Y": 0, "L1_G": 0, ...}
    
    Returns:
        bool: True if publish was successful/queued, False otherwise.
    """
    global _mqtt_client, _is_connected
    
    if _mqtt_client is None or not _is_connected:
        return False
    
    try:
        payload = json.dumps(plc_data)
        result = _mqtt_client.publish(MQTT_TOPIC, payload, qos=MQTT_QOS)
        
        if result.rc == mqtt.MQTT_ERR_SUCCESS:
            print(f"[MQTT] Publish Success | Topic: {MQTT_TOPIC} | Payload: {payload}")
            return True
        else:
            print(f"[MQTT] Publish failed with code {result.rc}")
            return False
    except Exception as e:
        print(f"[MQTT] Publish error: {e}")
        return False


def disconnect_mqtt() -> None:
    """Disconnect from the MQTT broker."""
    global _mqtt_client, _is_connected
    
    if _mqtt_client is not None:
        try:
            _mqtt_client.loop_stop()
            _mqtt_client.disconnect()
            _is_connected = False
            print("[MQTT] Disconnected from broker")
        except Exception as e:
            print(f"[MQTT] Disconnection error: {e}")


def get_mqtt_status() -> Dict[str, object]:
    """
    Get the current MQTT connection status.
    
    Returns:
        dict: Status information including connection state and broker details.
    """
    global _is_connected
    return {
        "connected": _is_connected,
        "broker": MQTT_BROKER_HOST,
        "port": MQTT_BROKER_PORT,
        "topic": MQTT_TOPIC,
        "qos": MQTT_QOS,
    }
