import cv2
import time
import math
from collections import defaultdict, deque


class SpeedEstimator:
    def __init__(
        self,
        pixels_per_meter=8.0,
        speed_limit=60,
        history_size=10,
        calibration_enabled=False
    ):
        """
        Vehicle Speed Estimation System.

        pixels_per_meter:
            Camera calibration factor.
            Replace 8.0 with a value obtained from real-world calibration.

        speed_limit:
            Speed alert threshold in km/h.

        calibration_enabled:
            Set True only after calibrating the camera.
        """

        self.pixels_per_meter = pixels_per_meter
        self.speed_limit = speed_limit
        self.history_size = history_size
        self.calibration_enabled = calibration_enabled

        self.vehicle_positions = {}
        self.vehicle_speeds = defaultdict(
            lambda: deque(maxlen=history_size)
        )

        self.vehicle_last_seen = {}

    def calculate_distance(self, p1, p2):
        """Calculate pixel distance between two positions."""

        return math.sqrt(
            (p2[0] - p1[0]) ** 2 +
            (p2[1] - p1[1]) ** 2
        )

    def calculate_speed(self, track_id, center, current_time=None):
        """
        Estimate vehicle speed using consecutive tracked positions.

        Returns speed in km/h only when calibration is enabled.
        Otherwise returns estimated pixel movement per second.
        """

        if current_time is None:
            current_time = time.time()

        speed = 0.0

        if track_id in self.vehicle_positions:

            previous_center, previous_time = (
                self.vehicle_positions[track_id]
            )

            time_difference = current_time - previous_time

            if time_difference > 0:

                distance_pixels = self.calculate_distance(
                    previous_center,
                    center
                )

                pixel_speed = (
                    distance_pixels / time_difference
                )

                if self.calibration_enabled:
                    distance_meters = (
                        distance_pixels / self.pixels_per_meter
                    )

                    speed = distance_meters * 3.6 / (
                        time_difference
                    )
                else:
                    speed = pixel_speed

                self.vehicle_speeds[track_id].append(speed)

        self.vehicle_positions[track_id] = (
            center,
            current_time
        )

        self.vehicle_last_seen[track_id] = current_time

        if self.vehicle_speeds[track_id]:
            return sum(self.vehicle_speeds[track_id]) / len(
                self.vehicle_speeds[track_id]
            )

        return 0.0

    def estimate_speeds(self, frame, detections):
        """
        Estimate speed for all tracked vehicles.

        detections format:
        [
            {
                "id": 1,
                "bbox": (x1, y1, x2, y2)
            }
        ]
        """

        current_time = time.time()

        for detection in detections:

            track_id = detection.get("id")
            bbox = detection.get("bbox")

            if track_id is None or bbox is None:
                continue

            x1, y1, x2, y2 = map(int, bbox)

            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2

            speed = self.calculate_speed(
                track_id,
                (center_x, center_y),
                current_time
            )

            if self.calibration_enabled:
                speed_text = f"{speed:.1f} km/h"
                color = (
                    (0, 0, 255)
                    if speed > self.speed_limit
                    else (0, 255, 0)
                )
            else:
                speed_text = f"{speed:.1f} px/s"
                color = (0, 255, 255)

            cv2.putText(
                frame,
                speed_text,
                (x1, y2 + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

            if (
                self.calibration_enabled
                and speed > self.speed_limit
            ):
                cv2.putText(
                    frame,
                    "OVERSPEED!",
                    (x1, y2 + 45),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 255),
                    2
                )

        self.cleanup_old_tracks(current_time)

        return frame

    def cleanup_old_tracks(self, current_time, timeout=10):
        """Remove stale vehicle tracking records."""

        expired_ids = [
            track_id
            for track_id, last_seen in self.vehicle_last_seen.items()
            if current_time - last_seen > timeout
        ]

        for track_id in expired_ids:
            self.vehicle_positions.pop(track_id, None)
            self.vehicle_speeds.pop(track_id, None)
            self.vehicle_last_seen.pop(track_id, None)

    def get_speed_data(self):
        """Return average speed for each tracked vehicle."""

        return {
            track_id: (
                sum(speeds) / len(speeds)
                if speeds else 0.0
            )
            for track_id, speeds in self.vehicle_speeds.items()
        }

    def reset(self):
        """Reset all speed tracking information."""

        self.vehicle_positions.clear()
        self.vehicle_speeds.clear()
        self.vehicle_last_seen.clear()