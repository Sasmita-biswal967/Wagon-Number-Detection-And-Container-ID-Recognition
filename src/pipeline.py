import cv2
import pandas as pd

from src.detector import WNIRDetector
from src.ocr import TextRecognizer


class WNIRPipeline:

    def __init__(self, model_dir="models"):

        self.detector = WNIRDetector(model_dir)
        self.recognizer = TextRecognizer()

    def predict(self, image, confidence=0.15, imgsz=1280):

        annotated = image.copy()

        detections = self.detector.detect(
            image,
            wagon_confidence=confidence,
            container_confidence=confidence,
            imgsz=imgsz
        )

        records = []

        height, width = image.shape[:2]

        for detection in detections:

            category = detection["category"]
            x1, y1, x2, y2 = detection["bbox"]

            detection_confidence = detection["confidence"]

            # Add padding around the detected region
            pad_x = int((x2 - x1) * 0.05)
            pad_y = int((y2 - y1) * 0.10)

            crop_x1 = max(0, x1 - pad_x)
            crop_y1 = max(0, y1 - pad_y)
            crop_x2 = min(width, x2 + pad_x)
            crop_y2 = min(height, y2 + pad_y)

            crop = image[
                crop_y1:crop_y2,
                crop_x1:crop_x2
            ]

            text, ocr_confidence = self.recognizer.recognize(crop)

            display_text = text if text else "Unreadable"

            color = (0, 255, 0)

            cv2.rectangle(
                annotated,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            label = f"{category}: {display_text}"

            cv2.putText(
                annotated,
                label,
                (x1, max(25, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

            records.append({
                "Category": category,
                "Recognized Text": text,
                "Detection Confidence": round(
                    detection_confidence, 4
                ),
                "OCR Confidence": round(
                    ocr_confidence, 4
                ),
                "X1": x1,
                "Y1": y1,
                "X2": x2,
                "Y2": y2
            })

        results_df = pd.DataFrame(records)

        return annotated, results_df
