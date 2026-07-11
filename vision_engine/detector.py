import cv2
import numpy as np
from ultralytics import YOLO

class VehicleDetector:
    def __init__(self, model_path="yolov8n.pt"):
        self.model = YOLO(model_path)
        # COCO IDs for car (2), motorcycle (3), bus (5), truck (7)
        self.target_classes = [2, 3, 5, 7]

    def detect_and_count(self, frame, roi_polygon=None):
        """
        Detects vehicles in a frame and returns the count.
        If roi_polygon is provided, only counts vehicles within the ROI.
        
        :param frame: The video frame from OpenCV
        :param roi_polygon: List of (x, y) coordinates defining a polygon, e.g., [(10, 10), (100, 10), (100, 100), (10, 100)]
        :return: count, annotated_frame
        """
        results = self.model(frame, classes=self.target_classes, verbose=False)
        count = 0
        
        annotated_frame = frame.copy()
        
        # If an ROI is provided, draw it
        if roi_polygon:
            pts = np.array(roi_polygon, np.int32)
            pts = pts.reshape((-1, 1, 2))
            cv2.polylines(annotated_frame, [pts], isClosed=True, color=(255, 0, 0), thickness=2)
            
        for result in results[0].boxes:
            # result.xyxy is [[x1, y1, x2, y2]]
            box = result.xyxy[0].cpu().numpy()
            x1, y1, x2, y2 = map(int, box)
            
            # Use the center bottom of the bounding box to check if inside ROI
            center_x = (x1 + x2) // 2
            center_y = y2
            
            in_roi = True
            if roi_polygon:
                # cv2.pointPolygonTest returns >0 if inside, 0 if on boundary, <0 if outside
                dist = cv2.pointPolygonTest(np.array(roi_polygon, np.int32), (center_x, center_y), False)
                in_roi = dist >= 0
                
            if in_roi:
                count += 1
                # Draw green bounding box for counted vehicles
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.circle(annotated_frame, (center_x, center_y), 4, (0, 0, 255), -1)
            else:
                # Draw red bounding box for ignored vehicles
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                
        return count, annotated_frame

    def detect_boxes(self, frame):
        """
        Detects vehicles in a frame and returns raw bounding box data.
        
        :param frame: The video frame from OpenCV
        :return: list of dicts with keys 'bbox' (x1,y1,x2,y2), 'center' (cx,cy)
        """
        results = self.model(frame, classes=self.target_classes, verbose=False)
        detections = []
        
        for result in results[0].boxes:
            box = result.xyxy[0].cpu().numpy()
            x1, y1, x2, y2 = map(int, box)
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2
            detections.append({
                'bbox': (x1, y1, x2, y2),
                'center': (center_x, center_y)
            })
        
        return detections
