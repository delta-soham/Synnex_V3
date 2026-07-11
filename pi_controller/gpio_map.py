from gpiozero import LED

# Map lanes to their (Red, Yellow, Green) GPIO pins
LANE_PINS = {
    1: {'red': 17, 'yellow': 27, 'green': 22},
    2: {'red': 10, 'yellow': 9, 'green': 11},
    3: {'red': 5, 'yellow': 6, 'green': 13},
    4: {'red': 19, 'yellow': 26, 'green': 21}
}

def get_led_objects():
    lanes = {}
    for lane_id, pins in LANE_PINS.items():
        lanes[lane_id] = {
            'red': LED(pins['red']),
            'yellow': LED(pins['yellow']),
            'green': LED(pins['green'])
        }
    return lanes
