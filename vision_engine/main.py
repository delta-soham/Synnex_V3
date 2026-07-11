import cv2
import time
import paho.mqtt.publish as publish
from lane_source import LaneSource
from detector import VehicleDetector
from decision import TrafficDecisionEngine

# Configuration
BROKER_IP = "localhost" # Adjust if MQTT broker is on Pi
MQTT_TOPIC = "traffic/green_lane"
GREEN_DURATION = 10

def publish_decision(lane_id):
    try:
        publish.single(MQTT_TOPIC, str(lane_id), hostname=BROKER_IP)
        print(f"[MQTT] Published: {lane_id} to {MQTT_TOPIC}")
    except Exception as e:
        print(f"[MQTT] Failed to publish decision: {e}")

def main():
    print("Initializing Vision Engine...")
    
    # Configure your 4 lanes here (webcam, file, youtube)
    lanes = {
        1: LaneSource('file', '../sample_video1.mp4'),  # Replace with actual paths/urls later
        2: LaneSource('file', '../sample_video2.mp4'),
        3: LaneSource('file', '../sample_video3.mp4'),
        4: LaneSource('file', '../sample_video4.mp4')
    }
    
    detector = VehicleDetector(model_path="../models/yolov8n.pt")
    decision_engine = TrafficDecisionEngine(publish_callback=publish_decision, green_duration=GREEN_DURATION)
    
    # Example ROI for each lane (can be customized based on camera angle)
    rois = {
        1: None,
        2: None,
        3: None,
        4: None
    }
    
    decision_engine.start()
    
    try:
        while True:
            lane_counts = {}
            frames_to_display = {}
            
            for lane_id, source in lanes.items():
                ret, frame = source.read_frame()
                if ret:
                    # Resize frame for performance
                    frame = cv2.resize(frame, (640, 480))
                    
                    count, annotated_frame = detector.detect_and_count(frame, roi_polygon=rois[lane_id])
                    lane_counts[lane_id] = count
                    
                    # Add count text to frame
                    cv2.putText(annotated_frame, f"Count: {count}", (20, 40), 
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                    frames_to_display[lane_id] = annotated_frame
                else:
                    lane_counts[lane_id] = 0
                    
            decision_engine.update_counts(lane_counts)
            
            # Display results
            for lane_id, frame in frames_to_display.items():
                cv2.imshow(f"Lane {lane_id}", frame)
                
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    except KeyboardInterrupt:
        print("Stopping...")
    finally:
        decision_engine.stop()
        for source in lanes.values():
            source.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
