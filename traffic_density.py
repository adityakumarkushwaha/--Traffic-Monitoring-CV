import cv2
from collections import deque


class TrafficDensity:
    def __init__(
        self,
        history_size=10,
        low_threshold=5,
        medium_threshold=15,
        high_threshold=25
    ):
        """
        Traffic Density and Congestion Analysis.

        Thresholds represent vehicle count inside ROI,
        not vehicles per kilometer.
        """

        self.history_size = history_size

        self.low_threshold = low_threshold
        self.medium_threshold = medium_threshold
        self.high_threshold = high_threshold

        self.density_history = deque(maxlen=history_size)

        self.current_density = 0
        self.congestion_level = "LOW"

        self.colors = {
            "LOW": (0, 255, 0),
            "MEDIUM": (0, 255, 255),
            "HIGH": (0, 165, 255),
            "HEAVY": (0, 0, 255)
        }

    def calculate_density(self, detections):
        """
        Calculate vehicle density from tracked detections.
        """

        vehicle_count = 0

        for detection in detections:

            if detection.get("id") is None:
                continue

            if detection.get("bbox") is None:
                continue

            vehicle_count += 1

        self.current_density = vehicle_count

        self.density_history.append(vehicle_count)

        self.classify_congestion()

        return self.current_density

    def classify_congestion(self):
        """
        Classify traffic congestion based on vehicle count.
        """

        count = self.current_density

        if count <= self.low_threshold:
            self.congestion_level = "LOW"

        elif count <= self.medium_threshold:
            self.congestion_level = "MEDIUM"

        elif count <= self.high_threshold:
            self.congestion_level = "HIGH"

        else:
            self.congestion_level = "HEAVY"

        return self.congestion_level

    def get_average_density(self):
        """
        Calculate average density from recent frames.
        """

        if not self.density_history:
            return 0

        return sum(self.density_history) / len(
            self.density_history
        )

    def get_density_percentage(self):
        """
        Calculate relative density percentage.
        Maximum reference count is 30 vehicles.
        """

        percentage = (self.current_density / 30) * 100

        return min(round(percentage, 2), 100)

    def draw_density(self, frame, detections=None):
        """
        Draw traffic density information on frame.
        """

        if detections is not None:
            self.calculate_density(detections)

        color = self.colors[self.congestion_level]

        percentage = self.get_density_percentage()

        cv2.rectangle(
            frame,
            (10, 190),
            (300, 340),
            (30, 30, 30),
            -1
        )

        information = [
            f"Vehicles: {self.current_density}",
            f"Congestion: {self.congestion_level}",
            f"Density: {percentage:.1f}%",
            f"Average: {self.get_average_density():.1f}"
        ]

        y = 220

        for text in information:

            cv2.putText(
                frame,
                text,
                (20, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

            y += 30

        return frame

    def get_density_data(self):
        """
        Return density information for dashboard.
        """

        return {
            "vehicle_count": self.current_density,
            "congestion_level": self.congestion_level,
            "density_percentage": self.get_density_percentage(),
            "average_density": round(
                self.get_average_density(), 2
            )
        }

    def reset(self):
        """
        Reset density history.
        """

        self.density_history.clear()

        self.current_density = 0
        self.congestion_level = "LOW"