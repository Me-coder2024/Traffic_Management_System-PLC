"""
===========================================================================
MQTT TEST SUBSCRIBER - Verify Traffic Controller Signal Publishing
===========================================================================

This is a test utility to verify that the traffic controller is correctly
publishing PLC signal states to the MQTT broker. It subscribes to the
traffic/plc_outputs topic and displays all received messages.

Usage:
    python mqtt_test_subscriber.py

The subscriber will:
1. Connect to the Mosquitto broker (localhost:1883)
2. Subscribe to traffic/plc_outputs topic
3. Display all received PLC signal states
4. Run until stopped (Ctrl+C)

Expected output format:
    Topic: traffic/plc_outputs
    Payload: {"L1_R": 1, "L1_Y": 0, "L1_G": 0, "L2_R": 0, ...}

"""

import json
import paho.mqtt.client as mqtt
from datetime import datetime


# ========================================================================
# MQTT CONFIGURATION
# ========================================================================

MQTT_BROKER_HOST = "localhost"
MQTT_BROKER_PORT = 1883
MQTT_TOPIC = "traffic/plc_outputs"
MQTT_CLIENT_ID = "traffic_test_subscriber_v1"
MQTT_KEEPALIVE = 60


# ========================================================================
# GLOBAL STATE
# ========================================================================

_message_count = 0
_last_payload = None


# ========================================================================
# CALLBACK FUNCTIONS
# ========================================================================

def on_connect(client, userdata, flags, rc):
    """Callback for when the client connects to the broker."""
    if rc == 0:
        print(f"[{datetime.now().strftime('%H:%M:%S')}] Connected to broker at {MQTT_BROKER_HOST}:{MQTT_BROKER_PORT}")
        client.subscribe(MQTT_TOPIC, qos=1)
        print(f"[{datetime.now().strftime('%H:%M:%S')}] Subscribed to topic: {MQTT_TOPIC}")
        print(f"[{datetime.now().strftime('%H:%M:%S')}] Waiting for messages... (Press Ctrl+C to stop)")
        print("-" * 80)
    else:
        print(f"[ERROR] Connection failed with code {rc}")


def on_disconnect(client, userdata, rc):
    """Callback for when the client disconnects from the broker."""
    if rc != 0:
        print(f"[{datetime.now().strftime('%H:%M:%S')}] Unexpected disconnection (code {rc})")
    else:
        print(f"[{datetime.now().strftime('%H:%M:%S')}] Disconnected from broker")


def on_message(client, userdata, msg):
    """Callback for when a message is received from the broker."""
    global _message_count, _last_payload
    
    _message_count += 1
    timestamp = datetime.now().strftime('%H:%M:%S')
    
    try:
        payload_str = msg.payload.decode('utf-8')
        payload_dict = json.loads(payload_str)
        _last_payload = payload_dict

        missing_fields = []
        for field in ["active_lane", "next_selected_lane", "priority_scores", "priority_order"]:
            if field not in payload_dict:
                missing_fields.append(field)

        def format_signal_state(lane_id: int) -> str:
            red = payload_dict.get(f"L{lane_id}_R", 0)
            yellow = payload_dict.get(f"L{lane_id}_Y", 0)
            green = payload_dict.get(f"L{lane_id}_G", 0)
            return "RED" if red else ("YELLOW" if yellow else ("GREEN" if green else "UNKNOWN"))

        print("\n" + "=" * 57)
        print("TRAFFIC CONTROL DASHBOARD")
        print(f"ACTIVE LANE : {payload_dict.get('active_lane', 'UNKNOWN')}")
        print(f"NEXT SELECTED LANE : {payload_dict.get('next_selected_lane', 'UNKNOWN')}")
        print("\n---")
        print("SIGNAL STATUS")
        for lane_id in range(1, 5):
            print(f"Lane {lane_id} : {format_signal_state(lane_id)}")

        print("\n=================================================")
        print("PLC OUTPUTS (BINARY)")
        print("====================")
        print()
        for lane_id in range(1, 5):
            print(f"L{lane_id}_R = {payload_dict.get(f'L{lane_id}_R', 'MISSING')}")
            print(f"L{lane_id}_Y = {payload_dict.get(f'L{lane_id}_Y', 'MISSING')}")
            print(f"L{lane_id}_G = {payload_dict.get(f'L{lane_id}_G', 'MISSING')}")
            if lane_id < 4:
                print()
        print("=================================================")

        print("\n---")
        print("PRIORITY SCORES")
        priority_scores = payload_dict.get("priority_scores", {}) or {}
        for lane_id in range(1, 5):
            score = priority_scores.get(f"Lane{lane_id}")
            score_text = f"{score:.2f}" if isinstance(score, (int, float)) else "UNKNOWN"
            print(f"Lane {lane_id} : {score_text}")

        print("\n---")
        print("PRIORITY ORDER")
        priority_order = payload_dict.get("priority_order", []) or []
        if isinstance(priority_order, list) and priority_order:
            for idx, lane_id in enumerate(priority_order[:4], start=1):
                suffix = {1: '1st', 2: '2nd', 3: '3rd'}.get(idx, f'{idx}th')
                print(f"{suffix} -> Lane {lane_id}")
        else:
            print("Priority order not available")

        if missing_fields:
            print("\nWARNING: FIELD MISSING - " + ", ".join(missing_fields))
        print("\nMESSAGE RECEIVED SUCCESSFULLY")
        print("=" * 57)

    except json.JSONDecodeError:
        print(f"[{timestamp}] ERROR: Invalid JSON payload received")
        print(f"  Raw payload: {msg.payload.decode('utf-8')}")
        print("-" * 80)
    except Exception as e:
        print(f"[{timestamp}] ERROR: {e}")
        print("-" * 80)


def on_subscribe(client, userdata, mid, granted_qos):
    """Callback for when subscription is acknowledged."""
    print(f"Subscription acknowledged with QoS: {granted_qos}")


# ========================================================================
# MAIN
# ========================================================================

def main():
    print("\n" + "=" * 80)
    print("MQTT TEST SUBSCRIBER - Traffic Controller Signal State Verification")
    print("=" * 80)
    print(f"Broker: {MQTT_BROKER_HOST}:{MQTT_BROKER_PORT}")
    print(f"Topic: {MQTT_TOPIC}")
    print("=" * 80 + "\n")
    
    client = mqtt.Client(client_id=MQTT_CLIENT_ID)
    client.on_connect = on_connect
    client.on_disconnect = on_disconnect
    client.on_message = on_message
    client.on_subscribe = on_subscribe
    
    try:
        client.connect(MQTT_BROKER_HOST, MQTT_BROKER_PORT, MQTT_KEEPALIVE)
        client.loop_forever()
    except ConnectionRefusedError:
        print(f"[ERROR] Could not connect to broker at {MQTT_BROKER_HOST}:{MQTT_BROKER_PORT}")
        print("Make sure Mosquitto broker is running:")
        print("  - On Windows: mosquitto")
        print("  - On Linux: sudo systemctl start mosquitto")
        print("  - On macOS: brew services start mosquitto")
    except KeyboardInterrupt:
        print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Shutdown requested by user")
    finally:
        print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Disconnecting...")
        client.disconnect()
        client.loop_stop()
        print(f"[{datetime.now().strftime('%H:%M:%S')}] Closed. Received {_message_count} messages.")


if __name__ == "__main__":
    main()
