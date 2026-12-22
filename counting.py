import cv2
from collections import defaultdict


class VehicleCounter:
    def __init__(self, line_position=0.60, min_confidence=0.30):
        """
        Vehicle Counter

        line_position: Counting line position (0.0 to 1.0)
        min_confidence: Minimum detection confidence
        """

        self.line_position = line_position
        self.min_confidence = min_confidence

        self.counted_ids = set()
        self.previous_positions = {}

        self.vehicle_counts = defaultdict(int)

        self.total_count = 0
        self.in_count = 0
        self.out_count = 0

        self.vehicle_classes = {
            2: "Car",
            3: "Motorcycle",
            5: "Bus",
            7: "Truck"
        }

    def count_vehicles(self, frame, detections):
        """
        Count vehicles crossing the counting line.

        detections format:
        [
            {
                "id": 1,
                "class_id": 2,
                "confidence": 0.95,
                "bbox": (x1, y1, x2, y2)
            }
        ]
        """

        height, width = frame.shape[:2]
        count_line_y = int(height * self.line_position)

        cv2.line(
            frame,
            (0, count_line_y),
            (width, count_line_y),
            (0, 255, 255),
            2
        )

        for detection in detections:

            track_id = detection.get("id")
            class_id = detection.get("class_id")
            confidence = detection.get("confidence", 1.0)
            bbox = detection.get("bbox")

            if track_id is None or bbox is None:
                continue

            if confidence < self.min_confidence:
                continue

            if class_id not in self.vehicle_classes:
                continue

            x1, y1, x2, y2 = map(int, bbox)

            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2

            vehicle_name = self.vehicle_classes[class_id]

            previous_y = self.previous_positions.get(track_id)

            if previous_y is not None and track_id not in self.counted_ids:

                if previous_y < count_line_y <= center_y:

                    self.total_count += 1
                    self.in_count += 1
                    self.vehicle_counts[vehicle_name] += 1

                    self.counted_ids.add(track_id)

                elif previous_y > count_line_y >= center_y:

                    self.total_count += 1
                    self.out_count += 1
                    self.vehicle_counts[vehicle_name] += 1

                    self.counted_ids.add(track_id)

            self.previous_positions[track_id] = center_y

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            cv2.circle(
                frame,
                (center_x, center_y),
                4,
                (0, 0, 255),
                -1
            )

            cv2.putText(
                frame,
                f"{vehicle_name} ID:{track_id}",
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                2
            )

        self.draw_count_panel(frame)

        return frame

    def draw_count_panel(self, frame):

        cv2.rectangle(
            frame,
            (10, 10),
            (280, 175),
            (30, 30, 30),
            -1
        )

        information = [
            f"Total Vehicles: {self.total_count}",
            f"Incoming: {self.in_count}",
            f"Outgoing: {self.out_count}"
        ]

        y = 40

        for text in information:

            cv2.putText(
                frame,
                text,
                (20, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2
            )

            y += 35

        cv2.putText(
            frame,
            "VEHICLE COUNTING",
            (20, 160),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )

    def get_counts(self):

        return {
            "total": self.total_count,
            "incoming": self.in_count,
            "outgoing": self.out_count,
            "vehicle_types": dict(self.vehicle_counts)
        }

    def reset(self):

        self.counted_ids.clear()
        self.previous_positions.clear()

        self.vehicle_counts.clear()

        self.total_count = 0
        self.in_count = 0
        self.out_count = 0