import cv2
import numpy as np
import easyocr


class TextRecognizer:

    def __init__(self):

        import torch

        self.reader = easyocr.Reader(
            ["en"],
            gpu=torch.cuda.is_available()
        )

    def preprocess_variants(self, crop):

        if crop is None or crop.size == 0:
            return []

        height, width = crop.shape[:2]

        # Add padding around the detected text
        pad_x = max(5, int(width * 0.05))
        pad_y = max(5, int(height * 0.15))

        crop = cv2.copyMakeBorder(
            crop,
            pad_y,
            pad_y,
            pad_x,
            pad_x,
            cv2.BORDER_CONSTANT,
            value=(255, 255, 255)
        )

        # Enlarge crop
        crop = cv2.resize(
            crop,
            None,
            fx=3,
            fy=3,
            interpolation=cv2.INTER_CUBIC
        )

        gray = cv2.cvtColor(
            crop,
            cv2.COLOR_BGR2GRAY
        )

        # Variant 1: Grayscale
        variants = [gray]

        # Variant 2: CLAHE
        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        )

        enhanced = clahe.apply(gray)
        variants.append(enhanced)

        # Variant 3: Adaptive threshold
        threshold = cv2.adaptiveThreshold(
            enhanced,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31,
            11
        )

        variants.append(threshold)

        return variants

    def recognize(self, crop):

        variants = self.preprocess_variants(crop)

        if not variants:
            return "", 0.0

        best_text = ""
        best_confidence = 0.0

        for image in variants:

            results = self.reader.readtext(
                image,
                detail=1,
                paragraph=False,
                allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
            )

            if not results:
                continue

            # Sort text regions from left to right
            results.sort(
                key=lambda item: min(
                    point[0] for point in item[0]
                )
            )

            text = "".join(
                item[1].upper().replace(" ", "")
                for item in results
            )

            confidence = float(
                np.mean([item[2] for item in results])
            )

            if confidence > best_confidence:
                best_text = text
                best_confidence = confidence

        return best_text, best_confidence

