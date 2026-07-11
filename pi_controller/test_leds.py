import time
from gpio_map import get_led_objects

try:
    lanes = get_led_objects()
except Exception as e:
    print(f"Error initializing GPIO: {e}")
    exit(1)

def test_cycle():
    for lane_id, leds in lanes.items():
        print(f"Testing Lane {lane_id} LEDs")
        
        print("  Red ON")
        leds['red'].on()
        time.sleep(1)
        leds['red'].off()
        
        print("  Yellow ON")
        leds['yellow'].on()
        time.sleep(1)
        leds['yellow'].off()
        
        print("  Green ON")
        leds['green'].on()
        time.sleep(1)
        leds['green'].off()
        
    print("Test complete.")

if __name__ == "__main__":
    print("Starting LED hardware test...")
    try:
        test_cycle()
    except KeyboardInterrupt:
        print("Stopping...")
        for leds in lanes.values():
            leds['red'].off()
            leds['yellow'].off()
            leds['green'].off()
