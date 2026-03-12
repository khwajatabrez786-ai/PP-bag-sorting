# square_utils/square_validator.py
import cv2
import numpy as np


class SquareValidator:
    """Geometric validator for squares - stricter to reject triangles"""

    def validate_contour(self, contour):
        """
        Apply geometric rules to validate a square
        Returns: dictionary with results
        """
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)

        if perimeter == 0:
            return {'is_square': False, 'confidence': 0, 'rules_passed': []}

        # Approximate polygon to find vertices
        epsilon = 0.02 * perimeter
        approx = cv2.approxPolyDP(contour, epsilon, True)
        vertices = len(approx)

        # Get bounding rect
        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = max(w, h) / min(w, h) if min(w, h) > 0 else 0

        # Get hull for solidity
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        solidity = area / hull_area if hull_area > 0 else 0

        rules_passed = []
        confidence = 0.0

        # ===== STRICT SQUARE RULES =====

        # Rule 1: MUST have exactly 4 vertices (triangles have 3)
        if vertices == 4:
            rules_passed.append(f"✓ Has exactly 4 vertices")
            confidence += 0.4
        else:
            return {'is_square': False, 'confidence': 0,
                    'rules_passed': [f"✗ Has {vertices} vertices (needs 4)"]}

        # Rule 2: Aspect ratio must be very close to 1 (true square)
        if aspect_ratio <= 1.15:  # Stricter: was 1.2
            rules_passed.append(f"✓ Aspect ratio: {aspect_ratio:.2f}")
            confidence += 0.3
        else:
            return {'is_square': False, 'confidence': 0,
                    'rules_passed': [f"✗ Aspect ratio: {aspect_ratio:.2f} (too oblong)"]}

        # Rule 3: Must be convex
        if solidity > 0.92:  # Slightly stricter
            rules_passed.append(f"✓ Convex shape")
            confidence += 0.2
        else:
            return {'is_square': False, 'confidence': 0,
                    'rules_passed': [f"✗ Not convex"]}

        # Rule 4: Calculate and check angles (must be ~90°)
        pts = approx.reshape(4, 2)
        angles = []
        side_lengths = []

        for i in range(4):
            # Calculate side lengths
            p1 = pts[i]
            p2 = pts[(i + 1) % 4]
            side_length = np.linalg.norm(p2 - p1)
            side_lengths.append(side_length)

            # Calculate angle at vertex
            p_prev = pts[i - 1]
            p_curr = pts[i]
            p_next = pts[(i + 1) % 4]

            v1 = p_prev - p_curr
            v2 = p_next - p_curr

            dot = np.dot(v1, v2)
            norm1 = np.linalg.norm(v1)
            norm2 = np.linalg.norm(v2)

            if norm1 > 0 and norm2 > 0:
                cos_angle = dot / (norm1 * norm2)
                cos_angle = np.clip(cos_angle, -1, 1)
                angle = np.degrees(np.arccos(cos_angle))
                angles.append(angle)

        # Rule 4a: All angles should be close to 90°
        if angles and all(80 <= a <= 100 for a in angles):
            rules_passed.append(f"✓ All angles ~90°")
            confidence += 0.1
        else:
            return {'is_square': False, 'confidence': 0,
                    'rules_passed': [f"✗ Angles not 90°: {[int(a) for a in angles]}"]}

        # Rule 4b: All sides should be roughly equal (square property)
        if side_lengths:
            avg_side = np.mean(side_lengths)
            side_variation = max(side_lengths) / min(side_lengths) if min(side_lengths) > 0 else 0

            if side_variation <= 1.2:  # Sides within 20% of each other
                rules_passed.append(f"✓ Sides roughly equal")
                confidence += 0.0  # No extra confidence, but passes
            else:
                return {'is_square': False, 'confidence': 0,
                        'rules_passed': [f"✗ Sides too different: ratio {side_variation:.2f}"]}

        # Final decision
        is_square = confidence >= 0.7

        return {
            'is_square': is_square,
            'confidence': confidence,
            'vertices': vertices,
            'aspect_ratio': aspect_ratio,
            'solidity': solidity,
            'angles': angles if angles else [],
            'side_lengths': side_lengths,
            'area': area,
            'perimeter': perimeter,
            'type': 'square',
            'rules_passed': rules_passed
        }