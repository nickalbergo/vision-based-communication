# Nick Albergo
# Contour objects used for VBC that store relevant information used for matching with VBCObjects
import math

# Parent object that holds the minimum amount of contour information for matching
class SimpleContour:
    def __init__(self, center: tuple):
        self.center = center
        self.closest_id = -1
        self.closest_distance = math.inf

# Angle and magnitude are used in MBC and are stored with contour object for faster processing
class Contour(SimpleContour):
    def __init__(self, center: tuple, angle: float, mag: float):
        super().__init__(center)
        self.angle = angle
        self.magnitude = mag