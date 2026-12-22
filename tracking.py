import cv2
from ultralytics import YOLO


class VehicleTracker:
    def __init__(
        self,
        model_path="models/best.pt",
        confidence=0.35,
        iou=0.50,
        tracker="bytetrack.yaml"
    ):
        """
        Vehicle Detection and Tracking System
        """

        self.model = YOLO(model_path)

        self.confidence = confidence
        self.iou = iou
        self.tracker = tracker

        self.vehicle_classes = {
            2: "Car",
            3: "Motorcycle",
            5: "Bus",
            7: "Truck"
        }

        self.colors = {
            "Car": (0, 255, 0),
            "Motorcycle": (255, 0, 0),
            "Bus": (0, 165, 255),
            "Truck": (255, 0, 255)
        }

    def track_vehicles(self, frame):
        """
        Detect and track vehicles in a frame.

        Returns:
            annotated_frame
            detections
        """

        results = self.model.track(
            source=frame,
            persist=True,
            tracker=self.tracker,
            conf=self.confidence,
            iou=self.iou,
            verbose=False
        )

        detections = []

        if not results:
            return frame, detections

        result = results[0]

        if result.boxes is None or result.boxes.id is None:
            return frame, detections

        boxes = result.boxes.xyxy.cpu().numpy()
        track_ids = result.boxes.id.int().cpu().tolist()
        classes = result.boxes.cls.int().cpu().tolist()
        confidences = result.boxes.conf.cpu().tolist()

        for box, track_id, class_id, confidence in zip(
            boxes,
            track_ids,
            classes,
            confidences
        ):

            if class_id not in self.vehicle_classes:
                continue

            x1, y1, x2, y2 = map(int, box)

            vehicle_name = self.vehicle_classes[class_id]

            detections.append({
                "id": int(track_id),
                "class_id": int(class_id),
                "class_name": vehicle_name,
                "confidence": float(confidence),
                "bbox": (x1, y1, x2, y2)
            })

            color = self.colors.get(
                vehicle_name,
                (0, 255, 0)
            )

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            label = f"{vehicle_name} ID:{track_id} {confidence:.2f}"

            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2
            )

        return frame, detections

    def reset_tracker(self):
        """
        Reset tracking state.
        """

        self.model.predictor = None