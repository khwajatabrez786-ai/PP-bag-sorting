# circle_utils/circle_validator.py
import cv2
import numpy as np


class CircleValidator:
    """Geometric validator for circles - same concept as triangle validator"""

    def validate_contour(self, contour):
        """
        Apply geometric rules to validate a circle
        Returns: dictionary with results
        """
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)

        if perimeter == 0:
            return {'is_circle': False, 'confidence': 0, 'rules_passed': []}

        # Calculate circularity (perfect circle = 1.0)
        circularity = 4 * np.pi * area / (perimeter * perimeter)

        # Get bounding rect to check aspect ratio
        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = max(w, h) / min(w, h) if min(w, h) > 0 else 0

        # Get hull to check convexity
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        solidity = area / hull_area if hull_area > 0 else 0

        # Circle validation rules
        rules_passed = []
        confidence = 0.0

        # Rule 1: Circularity should be close to 1.0
        if 0.85 <= circularity <= 1.15:
            rules_passed.append(f"✓ Circularity: {circularity:.2f}")
            confidence += 0.4
        else:
            return {'is_circle': False, 'confidence': 0, 'rules_passed': rules_passed}

        # Rule 2: Aspect ratio should be near 1 (not elongated)
        if aspect_ratio <= 1.15:  # Stricter! Squares will fail
            rules_passed.append(f"✓ Aspect ratio: {aspect_ratio:.2f}")
            confidence += 0.3
        else:
            return {'is_circle': False, 'confidence': 0, 'rules_passed': rules_passed}

        # Rule 3: Should be convex (no dents)
        if solidity > 0.9:
            rules_passed.append(f"✓ Solidity: {solidity:.2f}")
            confidence += 0.2
        else:
            return {'is_circle': False, 'confidence': 0, 'rules_passed': rules_passed}

        # Rule 4: Should have many vertices (round shape)
        epsilon = 0.02 * perimeter
        approx = cv2.approxPolyDP(contour, epsilon, True)
        vertices = len(approx)

        if vertices > 6:
            rules_passed.append(f"✓ Has {vertices} vertices (round)")
            confidence += 0.1
        else:
            rules_passed.append(f"⚠ Only {vertices} vertices (may be polygon)")

        return {
            'is_circle': confidence >= 0.7,
            'confidence': confidence,
            'circularity': circularity,
            'aspect_ratio': aspect_ratio,
            'solidity': solidity,
            'vertices': vertices,
            'area': area,
            'perimeter': perimeter,
            'type': 'circle',
            'rules_passed': rules_passed
        }