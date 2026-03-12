# utils/geometric_validator.py
import cv2
import numpy as np


class GeometricTriangleValidator:
    """STRICT triangle validator - no false positives"""

    def validate_contour(self, contour):
        """
        VERY STRICT triangle validation
        Returns: dict with is_triangle, confidence, type
        """
        # Approximate the contour
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.04 * peri, True)

        # MUST have exactly 3 vertices
        if len(approx) != 3:
            return {'is_triangle': False, 'confidence': 0, 'type': 'unknown'}

        # Get the three points
        pts = approx.reshape(3, 2)

        # Calculate side lengths
        sides = [
            np.linalg.norm(pts[1] - pts[0]),
            np.linalg.norm(pts[2] - pts[1]),
            np.linalg.norm(pts[0] - pts[2])
        ]

        # Calculate area - MUST be significant
        area = cv2.contourArea(contour)
        if area < 1500:  # MUCH larger minimum area
            return {'is_triangle': False, 'confidence': 0, 'type': 'unknown'}

        # STRICT triangle inequality check
        if not (sides[0] + sides[1] > sides[2] * 1.1 and  # 10% margin
                sides[1] + sides[2] > sides[0] * 1.1 and
                sides[2] + sides[0] > sides[1] * 1.1):
            return {'is_triangle': False, 'confidence': 0, 'type': 'unknown'}

        # Calculate angles precisely
        angles = []
        for i in range(3):
            p1 = pts[i]
            p2 = pts[(i + 1) % 3]
            p3 = pts[(i + 2) % 3]

            v1 = p1 - p2
            v2 = p3 - p2

            # Normalize vectors
            v1_norm = v1 / np.linalg.norm(v1)
            v2_norm = v2 / np.linalg.norm(v2)

            # Dot product for angle
            dot = np.clip(np.dot(v1_norm, v2_norm), -1, 1)
            angle = np.degrees(np.arccos(dot))
            angles.append(angle)

        # Angles should be between 30 and 120 degrees (reasonable triangle)
        if not all(30 < a < 120 for a in angles):
            return {'is_triangle': False, 'confidence': 0, 'type': 'unknown'}

        # Sum should be close to 180
        angle_sum = sum(angles)
        if abs(angle_sum - 180) > 20:  # Within 20 degrees
            return {'is_triangle': False, 'confidence': 0, 'type': 'unknown'}

        # Check aspect ratio - triangles shouldn't be too elongated
        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = max(w, h) / min(w, h) if min(w, h) > 0 else 0
        if aspect_ratio > 3:  # Not too skinny
            return {'is_triangle': False, 'confidence': 0, 'type': 'unknown'}

        # Calculate confidence based on how perfect the triangle is
        # Perfect triangle = sides roughly equal, angles near 60
        side_ratio = max(sides) / min(sides) if min(sides) > 0 else 0
        angle_ideal = sum(abs(a - 60) for a in angles) / 3

        confidence = 1.0 - (min(1.0, (side_ratio - 1) / 2 + angle_ideal / 60))
        confidence = max(0.5, min(1.0, confidence))  # Clamp between 0.5 and 1.0

        return {
            'is_triangle': confidence > 0.65,  # Higher threshold
            'confidence': confidence,
            'type': 'triangle',
            'vertices': 3,
            'area': area,
            'sides': sides,
            'angles': angles
        }