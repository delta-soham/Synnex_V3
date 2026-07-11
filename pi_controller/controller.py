import time
import paho.mqtt.client as mqtt
from gpio_map import get_led_objects

BROKER_IP = "localhost" # Adjust based on setup
MQTT_TOPIC = "traffic/green_lane"
YELLOW_DURATION = 2

# Initialize GPIO
try:
    lanes = get_led_objects()
except Exception as e:
    print(f"Error initializing GPIO (Are you on a Raspberry Pi?): {e}")
    # Mocking for PC testing
    lanes = {i: {'red': None, 'yellow': None, 'green': None} for i in range(1, 5)}

current_green_lane = None

def set_all_red():
    for lane_id, leds in lanes.items():
        if leds['red']: leds['red'].on()
        if leds['yellow']: leds['yellow'].off()
        if leds['green']: leds['green'].off()

def switch_to_green(lane_id):
    global current_green_lane
    
    # If same lane, do nothing
    if current_green_lane == lane_id:
        return
        
    print(f"Switching lane {current_green_lane} to {lane_id}")
    
    # 1. Turn current green to yellow
    if current_green_lane is not None:
        if lanes[current_green_lane]['green']: lanes[current_green_lane]['green'].off()
        if lanes[current_green_lane]['yellow']: lanes[current_green_lane]['yellow'].on()
        time.sleep(YELLOW_DURATION)
        if lanes[current_green_lane]['yellow']: lanes[current_green_lane]['yellow'].off()
        if lanes[current_green_lane]['red']: lanes[current_green_lane]['red'].on()
    else:
        set_all_red()
        
    # 2. Turn new lane to green
    current_green_lane = lane_id
    if lanes[current_green_lane]['red']: lanes[current_green_lane]['red'].off()
    if lanes[current_green_lane]['green']: lanes[current_green_lane]['green'].on()

def on_connect(client, userdata, flags, rc):
    print(f"Connected to MQTT broker with result code {rc}")
    client.subscribe(MQTT_TOPIC)

def on_message(client, userdata, msg):
    try:
        lane_id = int(msg.payload.decode())
        if lane_id in lanes:
            switch_to_green(lane_id)
        else:
            print(f"Unknown lane ID received: {lane_id}")
    except ValueError:
        print(f"Invalid message format: {msg.payload}")

if __name__ == "__main__":
    print("Starting Pi Controller...")
    set_all_red()
    
    client = mqtt.Client()
    client.on_connect = on_connect
    client.on_message = on_message
    
    try:
        client.connect(BROKER_IP, 1883, 60)
        client.loop_forever()
    except KeyboardInterrupt:
        print("Shutting down...")
        set_all_red()
    except Exception as e:
        print(f"Connection failed: {e}")
