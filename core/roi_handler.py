# Nick Albergo
# Constructs a valid ROI for each VBC method and assists vbc_core in selecting appropriate frame
# as well as if the entire frame is needed or not
import numpy as np
import cv2
from typing import Tuple
from dataclasses import dataclass

# Contains coordinates, previous frame's ROI (if any), current frame's ROI (gray)
# roi_color is used to avoid grayscaling entire frame when unnecessary
@dataclass
class ROIBuffer:
    coords: tuple
    prev_roi: np.ndarray
    roi_gray: np.ndarray
    roi_color: np.ndarray
    
class ROIHandler:
    def __init__(self):
        # Stores ROIBuffer for each registered VBC mode
        self.rois: list[ROIBuffer] = []
        # Separate list for simply checking if ROI is ready for mode
        self.ready = []
        # Redundancy check for ready ROIs to save computation
        self.rois_defined = 0
        # Number of VBC modes registered
        self.num_modes = 0

    # Register mode with ROIHandler so we ca track when all ROIs are found
    def register_mode(self):
        self.num_modes += 1
        self.rois.append(None)
        self.ready.append(False)

    # Build ROI, return roi shape and store frame buffer
    # Does not account for small ROI after clamping, i.e. it is possible to create an ROI
    # smaller than the minimum expected value if it is close to boundaries and clamped
    def construct_roi(self, idx: int, frame: np.ndarray, origin: tuple, radius: int) -> tuple | None:
        if idx > (self.num_modes - 1):
            raise IndexError(f"Mode index {idx} out of range.")

        frame_height, frame_width = frame.shape[:2]

        # Get rectangular ROI coords
        x1 = int(round(origin[0] - radius))
        y1 = int(round(origin[1] - radius))
        x2 = int(round(origin[0] + radius))
        y2 = int(round(origin[1] + radius))

        # Clamp for slicing
        x1 = max(0, min(x1, frame_width))
        x2 = max(0, min(x2, frame_width))
        y1 = max(0, min(y1, frame_height))
        y2 = max(0, min(y2, frame_height))

        # Ensure valid (non-empty) ROI
        if x1 >= x2 or y1 >= y2:
            roi = None
            roi_buffer_gray = None
            roi_buffer = None
            self.ready[idx] = False
        else:
            roi = (x1, y1, x2, y2)
            # Preallocate gray buffer once per ROI
            h = y2 - y1
            w = x2 - x1
            roi_buffer_prev = None # np.empty((h, w), dtype=np.uint8)  # assume uint8 grayscale
            roi_buffer_gray = np.empty((h, w), dtype=np.uint8)  
            roi_buffer = np.empty((h, w, 3), dtype=frame.dtype) 
            self.rois_defined += 1
            self.ready[idx] = True

        self.rois[idx] = ROIBuffer(coords=roi, prev_roi=roi_buffer_prev, roi_gray=roi_buffer_gray, roi_color=roi_buffer)
        return roi

    # Clear ROI by index
    def clear_roi(self, idx: int):
        if 0 <= idx < len(self.rois):
            if self.rois[idx] is not None and self.rois_defined > 0:
                self.rois[idx] = None
                self.ready[idx] = False
                self.rois_defined -= 1

    # If all registered modes have built ROIs, it is no longer necessary to convert the entire frame to grayscale
    def all_rois_ready(self) -> bool:
        return self.num_modes == self.rois_defined

    # Check if ready by index
    def roi_ready(self, idx: int) -> bool:
        return self.ready[idx]

    # Copy into preallocated buffers and return ROIBuffer
    # construct_roi performs safety/bounds checks, so we skip here
    def get_roi(self, idx: int, frame: np.ndarray) -> ROIBuffer | None:
        if idx > (self.num_modes - 1):
            return None
        item = self.rois[idx]
        if item is None: # item.coords is None or item.roi_gray is None or item.roi_color is None:
            return None
        (x1, y1, x2, y2), roi_buffer_gray, roi_buffer = item.coords, item.roi_gray, item.roi_color
        np.copyto(roi_buffer, frame[y1:y2, x1:x2])
        tmp_gray = cv2.cvtColor(roi_buffer, cv2.COLOR_BGR2GRAY)
        np.copyto(roi_buffer_gray, tmp_gray)           
        return item

    # Takes previous frame and copies its corresponding ROI into buffer 
    def set_prev(self, idx: int, prev_frame: np.ndarray) -> np.ndarray | None:
        if idx > (self.num_modes - 1):
            return None
        (x1, y1, x2, y2) = self.rois[idx].coords
        h = y2 - y1
        w = x2 - x1
        self.rois[idx].prev_roi = np.empty((h, w), dtype=np.uint8)  
        np.copyto(self.rois[idx].prev_roi, prev_frame[y1:y2, x1:x2])            
        return self.rois[idx].prev_roi      