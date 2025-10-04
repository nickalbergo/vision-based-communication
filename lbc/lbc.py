# Nick Albergo
# Contains classes and methods for processing LBC contour analysis
import cv2
import numpy as np

import utils.helpers as util
from utils.colors import change_color, clear_color
from core.vbc_entities import VBC
from core.contours import SimpleContour
from lbc.entities import LECManagerFactory

# Motion-based communication through analysis and timing of contour data
class LBC(VBC):
    def __init__(self, mode_id, params, options):
        self.params = params
        self.options = options
        self._set_color()

        lecm = LECManagerFactory(
            text_color=self.text_color,
            reset_color=self.reset_color,
            pulse_history_len=params.SHIFT_HISTORY_LEN
            )
            
        super().__init__(mode_id=mode_id, manager=lecm, params=params, options=options)

        self.params = params
        self.options = options

    def draw(self, debug_frame):
        for lec_id, lec in self.manager.items():
            center = (int(lec.center[0]), int(lec.center[1]))
            if lec.is_active:
                lec_id = self.manager.active_id
                lec = self.manager[lec_id]
                v = lec.smag
                rx, ry = self._roi[0], self._roi[1]
                cv2.putText(debug_frame, f'LEC {lec_id} ({v})', (rx, ry - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2)
                cv2.putText(debug_frame, f'LEC {lec_id} ({v})', (rx, ry - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75,  self.params.DRAW_COLOR, 1)
            elif lec.pulsing:
                cv2.circle(debug_frame, center, 5, self.params.DRAW_COLOR, 2)
                v = lec.smag
                cv2.putText(debug_frame, f'LEC {lec_id} ({v})',
                    (center[0] + 15, center[1] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.params.DRAW_COLOR, 2)       

    def preallocate_frames(self, frame, reset=False):
        h, w = frame.shape[:2]

        self._prev_blur = np.empty((h, w), dtype=frame.dtype)
        self._curr_blur = np.empty_like(self._prev_blur)
        self._bright_diff = np.empty_like(self._prev_blur)

        self._led_thresh_mask = np.empty((h, w), dtype=np.uint8)
        self._lbc_mask = np.empty_like(self._led_thresh_mask)

        if not reset:
            self._set_resolution(frame)

    def _get_contours(self, frame):
        params = self.params
        options = self.options
        roi = self._roi
        
        # Find contours in the thresholded image
        contours, _ = cv2.findContours(frame.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contour_objects = []

        # Filter contours to keep only those likely to be LED centers
        for i, contour in enumerate(contours):
            area = cv2.contourArea(contour)
            if area < 1:  # Skip 0 area contours (points)
                continue

            M = cv2.moments(contour)
            if M["m00"] != 0:
                cX = int(M["m10"] / M["m00"])
                cY = int(M["m01"] / M["m00"])
            else:
                cX, cY = 0, 0

            if roi:
                cX += roi[0]
                cY += roi[1]

            new_contour = SimpleContour(center=(cX, cY))
            contour_objects.append(new_contour)

        return contour_objects

    def process_frame(self, prev_frame, frame, debug_frame, frame_count, timestamp, roi_handler):
        symbol = None
        params = self.params
        options = self.options
        roi = self._roi
        manager = self.manager

        # Blur
        cv2.GaussianBlur(prev_frame, (5,5), 0, dst=self._prev_blur)
        cv2.GaussianBlur(frame, (5,5), 0, dst=self._curr_blur)

        # Previous and current high intensity pixel regions and difference between them
        prev_bright_regions = cv2.inRange(self._prev_blur, params.T_BRIGHT_DELTA, (255,))
        bright_regions = cv2.inRange(self._curr_blur, params.T_BRIGHT_DELTA, (255,))
        cv2.absdiff(prev_bright_regions, bright_regions, dst=self._bright_diff)

        # Final LBC mask, dilated since LEDs can be small
        _, led_thresh_mask = cv2.threshold(self._curr_blur, params.T_BRIGHT, 255, cv2.THRESH_BINARY)
        lbc_mask = cv2.bitwise_and(led_thresh_mask, self._bright_diff)
        lbc_mask = cv2.dilate(lbc_mask, params.KERNEL, iterations=1)

        contour_objects = self._get_contours(frame=lbc_mask)

        lparams_local = params
        T_TRACK = lparams_local.T_TRACK
        T_PULSE = lparams_local.T_PULSE
        roi_flag = self._roi

        # Build arrays of centers from contours and manager
        cont_centers = np.array([c.center for c in contour_objects], dtype=float).reshape(-1, 2)
        mgr_items = list(manager.items()) 
        m = len(mgr_items)

        if m == 0:
            # Create new LBC objects only if there isn't an active communicator
            if not roi_flag:
                for c in contour_objects:
                    manager.create(center=c.center, start_time=timestamp)
        else:
            mgr_ids = [it[0] for it in mgr_items]
            mgr_objs = [it[1] for it in mgr_items]
            mgr_centers  = np.array([o.center for o in mgr_objs], dtype=float).reshape(-1, 2)

            matched_mgr_idx = set()  # Indices of manager items that are already matched

        if m > 0:
            matched_mgr_idx = set()
            dif = cont_centers[:, None, :] - mgr_centers[None, :, :]
            d2 = np.einsum('ijk->ij', dif * dif) 

            for ci in range(d2.shape[0]):
                # Mask out already matched manager indices
                if matched_mgr_idx:
                    mask = np.ones(m, dtype=bool)
                    mask[list(matched_mgr_idx)] = False
                    # Copy masked distances and find argmin among available
                    sub = d2[ci].copy()
                    sub[~mask] = np.inf
                else:
                    sub = d2[ci]

                min_idx = int(np.argmin(sub))
                min_d = float(np.sqrt(sub[min_idx]))

                # LBC matched with contour
                if min_d <= T_TRACK:
                    matched_mgr_idx.add(min_idx)
                    ledc = mgr_objs[min_idx]

                    # Track pulses if LED is not already on and enough timestamp has passed to filter out flickering
                    # Center is not updated as the LED is not expected to move
                    if (not ledc.pulsing) and (timestamp - ledc.last_updated > T_PULSE):
                        ledc.smag += 1
                        ledc.last_updated = timestamp
                        ledc.sdelim = 0

                    ledc.pulsing = True
                    ledc.detected = True
                else:
                    if not roi_flag:
                        manager.create(center=tuple(cont_centers[ci]), start_time=timestamp)

        for lec_id, lec in manager.items():
            lec.sdelim = (timestamp - lec.last_updated)
            removed = self.manager.garbage_collect(lec, params.T_EXP, life=lec.sdelim)

            # Skip rest of processing if the object is set to be removed
            if removed:
                if options.VERBOSE:
                    print(f"Removing timed-out LEC {lec_id}, last updated more than {self.params.T_EXP} ms ago")
                # End transmission if object removed was the active object
                if lec.is_active:
                    if self.options.VERBOSE:
                        change_color("red")
                        print(f"****** {self.__class__.__name__} TIMED OUT ******")
                        clear_color()
                        self._terminate_communications(roi_handler, frame_count)
                        return symbol
                continue

            # Wait for LED to pulse off
            if not lec.detected:
                lec.pulsing = False

                # 100ms delay for pulses
                # 100ms falling + 200ms delay = 300ms for IPI
                # this can always be raised slightly but not close to the delay in between pulses (which is 100ms falling + 200ms delay = 300ms)
                if (lec.smag > 0 and lec.sdelim >= params.T_DELIM):
                    if lec.is_active:
                        if options.VERBOSE:
                            print(lec)
                        symbol = lec.smag
                        self.message.append(symbol)
                        if options.VERBOSE:
                            change_color("Magenta")
                            print(f"### PULSE SEQUENCE DETECTED: LVU = {symbol}*")
                            clear_color()

                    lec.last_updated = timestamp
                    lec.add_shift(center=lec.center, smag=lec.smag, sdelim=lec.sdelim)
                    lec.smag = 0

                    # Returns x,y coordinates of origin, radius is set in config
                    # LED is not expected to move and only consists of a few pixels so there is no need for radius estimation 
                    roi_data = self._toggle_detector(lec)

                    if roi_data:
                        comm_origin = roi_data
                        comm_radius = params.ROI_SIZE

                        if not lec.is_active:
                            self._roi = roi_handler.construct_roi(idx=self.mode_id, frame=frame, origin=comm_origin, radius=comm_radius)

                            if self._roi:
                                self._begin_communications(lec, frame_count)
                        else:
                            self._terminate_communications(roi_handler, frame_count)
                            return symbol

                        lec.reset_shift_history()

            # Reset detected on all LEC for this frame
            lec.detected = False

        # Remove outdated objects, return current encoded symbol
        manager.recycle()
        return symbol

    def _toggle_detector(self, lec):
        pulses = lec.shift_history.smag   
        tc = self.params.TC       
        seq_len = len(tc) 

        # Only check length, if LED is close to edge of the screen that is ok
        # because the LED is not expected to move
        if len(pulses) < seq_len:
            return None

        # Simple check if pulse_history matches TC signal
        if tuple(pulses)[-seq_len:] == tuple(tc):
            centers = lec.shift_history.center
            # Estimate ROI origin only
            if len(centers) >= 3:
                x_avg = sum(centers[-3 + j][0] for j in range(3)) / 3
                y_avg = sum(centers[-3 + j][1] for j in range(3)) / 3
                return (x_avg, y_avg)
        return None