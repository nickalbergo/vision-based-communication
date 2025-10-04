# Nick Albergo
# Contains classes and methods for processing MBC optical flow/contour analysis
import cv2
import numpy as np
import math

import utils.helpers as util
from utils.colors import change_color, clear_color
from core.vbc_entities import VBC
from core.contours import Contour
from mbc.entities import OFCManagerFactory

# Motion-based communication through analysis of integrated optical flow/contour data
class MBC(VBC):
    def __init__(self, mode_id, params, options):
        self.params = params
        self.options = options
        self._set_color()

        ofcm = OFCManagerFactory(
            text_color=self.text_color,
            reset_color=self.reset_color,
            shift_history_len=params.SHIFT_HISTORY_LEN, 
            frame_history_len=params.FRAME_HISTORY_LEN, 
            theta_delta_history_len=params.ANGLE_DELTA_HISTORY_LEN, 
            pvar=params.PVAR, 
            mvar=params.MVAR
            )

        super().__init__(mode_id=mode_id, manager=ofcm, params=params, options=options)

        # Initialize Dense Inverse Search algorithm from cv2 using provided DIS parameters
        self._init_optical_flow(self.params.DIS)

        # Real-time display of LVU values when shift occurs
        self._onscreen_encoding = []
        # Dynamically estimated lexical vision unit value using ROI radius
        self._lvu = 0   
        # ROI origin
        self._origin = None
        # Flag to capture final shift before ending TC signal
        self._completed = False

    def draw(self, debug_frame):
        for ofc_id, ofc in self.manager.items():
            v = ofc.frame_history.smag[-1]
            formatted_msum = f"{v:.2f}"
            if not ofc.is_active:
                cv2.putText(debug_frame, f'OFC {ofc_id} ({formatted_msum})',
                            (int(ofc.center[0]) + 15, int(ofc.center[1]) - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6,  self.params.DRAW_COLOR, 1)
            else:
                rx, ry = self._roi[0], self._roi[1]
                cv2.putText(debug_frame, f'OFC {ofc_id} ({formatted_msum})', (rx, ry - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2)
                cv2.putText(debug_frame, f'OFC {ofc_id} ({formatted_msum})', (rx, ry - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75,  self.params.DRAW_COLOR, 1)

            for p in ofc.shift_history.center:
                px, py = int(p[0]), int(p[1])
                c_size = 7
                cv2.line(debug_frame, (px - c_size, py - c_size), (px + c_size, py + c_size), (0, 0, 255), 1)
                cv2.line(debug_frame, (px - c_size, py + c_size), (px + c_size, py - c_size), (0, 0, 255), 1)

            util.draw_arrow(debug_frame, (int(ofc.center[0]), int(ofc.center[1])), ofc.frame_history.sdelim[-1], ofc.current_mag, color=(30,255,30))
            if len(ofc.frame_history.sdelim) > 1:
                util.draw_arrow(debug_frame, (int(ofc.old_center[0]), int(ofc.old_center[1])), ofc.frame_history.sdelim[-2], ofc.old_mag, color=(30,255,255))

            if ofc.is_active:
                for lvu, cx, cy, th in self._onscreen_encoding[-2:]:
                    endpoint_x = round(cx + 50 * np.cos(th))
                    endpoint_y = round(cy + 50 * np.sin(th))
                    cv2.putText(debug_frame, f'{lvu} LVU', (int(endpoint_x), int(endpoint_y)), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 3)
                    cv2.putText(debug_frame, f'{lvu} LVU', (int(endpoint_x), int(endpoint_y)), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 0), 2)

    def preallocate_frames(self, frame, reset=False):
        h, w = frame.shape[:2]

        self._prev_blur = np.empty((h, w), dtype=frame.dtype) 
        self._cur_blur = np.empty_like(self._prev_blur)
        self._mfdiff = np.empty_like(self._prev_blur)

        self._tmp_float_mask = np.empty((h, w), dtype=np.float32)
        self._magnitude = np.empty((h, w), dtype=np.float32)
        self._angle = np.empty((h, w), dtype=np.float32)
        self._magnitude_mask = np.empty((h, w), dtype=np.float32)
        self._mbc_fft_mask = np.empty((h,w), dtype=np.float32)

        self._mbc_bin_mask = np.empty((h, w), dtype=np.uint8)
        self._mbc_final_mask = np.empty((h,w), dtype=np.uint8)
    
        self._init_gaussian_filter()

        if not reset:
            self._set_resolution(frame)

    # Extends parent method by clearing completed flag
    def abort(self, roi_handler, frame):
        self._completed = False
        super().abort(roi_handler, frame)

    # Initialize gaussian filter for FFT given frame shape
    def _init_gaussian_filter(self):
        rows, cols = self._magnitude_mask.shape
        crow, ccol = rows // 2, cols // 2
        x = np.linspace(-ccol, ccol, cols)
        y = np.linspace(-crow, crow, rows)
        X, Y = np.meshgrid(x, y)
        self.gaussian_filter = np.fft.fftshift(
            np.exp(-(X**2 + Y**2) / (2 * self.params.FFT_SIGMA**2))
        ).astype(np.float32)

    # Initialize dense inverse search optical flow using provided parameters
    def _init_optical_flow(self, params):
        dis_optflow = cv2.DISOpticalFlow_create()
        dis_optflow.setPatchSize(params.PATCH_SIZE)
        dis_optflow.setPatchStride(params.PATCH_STRIDE) 
        dis_optflow.setGradientDescentIterations(params.GD_ITER)  
        dis_optflow.setVariationalRefinementDelta(params.DELTA)
        dis_optflow.setVariationalRefinementAlpha(params.ALPHA) 
        dis_optflow.setVariationalRefinementGamma(params.GAMMA) 
        dis_optflow.setFinestScale(params.FINEST_SCALE) 
        dis_optflow.setVariationalRefinementIterations(params.VR_ITER) 
        self.dis_optflow = dis_optflow

    def _get_contours(self):
        params = self.params
        magnitude = self._magnitude    
        angle = self._angle                
        options = self.options
        roi = self._roi

        contours, _ = cv2.findContours(self._mbc_final_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contour_objects = []

        # Preallocated mask (uint8) reused each contour
        # create once when first needed, or ensure shape matches
        if not hasattr(self, "_contour_mask") or self._contour_mask.shape != magnitude.shape:
            self._contour_mask = np.empty(magnitude.shape, dtype=np.uint8)
        mask = self._contour_mask

        # Precompute sin/cos of angle for fast circular mean via mean-sin/mean-cos
        if not hasattr(self, "_sin_angle") or self._sin_angle.shape != angle.shape:
            self._sin_angle = np.sin(angle).astype(np.float32)
            self._cos_angle = np.cos(angle).astype(np.float32)
        else:
            # Update with current angle 
            np.copyto(self._sin_angle, np.sin(angle, dtype=np.float32))
            np.copyto(self._cos_angle, np.cos(angle, dtype=np.float32))

        for contour in contours:
            area = cv2.contourArea(contour)
            # Skip small contours
            if area < params.T_AREA:
                continue

            mask.fill(0)
            cv2.drawContours(mask, [contour], -1, 255, thickness=cv2.FILLED)
            mean_mag = cv2.mean(magnitude, mask=mask)[0]

            # Skip 0 mean areas of magnitudew within contours
            if mean_mag == 0:
                continue

            # Compute centroid from contour moments
            M = cv2.moments(contour)
            if M["m00"] != 0:
                cX = int(M["m10"] / M["m00"])
                cY = int(M["m01"] / M["m00"])
            else:
                cX, cY = 0, 0

            # Adjust for ROI frame if necessary
            if roi:
                cX += roi[0]
                cY += roi[1]

            # Circular mean using precomputed sin/cos + cv2.mean(mask)
            mean_sin = cv2.mean(self._sin_angle, mask=mask)[0]
            mean_cos = cv2.mean(self._cos_angle, mask=mask)[0]
            current_angle = math.atan2(mean_sin, mean_cos)

            # Create Contour object, append to returned list
            new_contour = Contour(center=(cX, cY),
                                angle=current_angle,
                                mag=mean_mag)
            contour_objects.append(new_contour)

        # Create manager objects once (if manager empty)
        if contour_objects and self.manager.empty():
            for c in contour_objects:
                self.manager.create(center=c.center, mag=c.magnitude, angle=c.angle, start_frame=0)

        return contour_objects
            
    def process_frame(self, prev_frame, frame, debug_frame, frame_count, timestamp, roi_handler):
        # Decoded symbol (if any) from frame
        symbol = None

        cv2.GaussianBlur(prev_frame, (5,5), 0, dst=self._prev_blur)
        cv2.GaussianBlur(frame,      (5,5), 0, dst=self._cur_blur)
        cv2.absdiff(self._prev_blur, self._cur_blur, dst=self._mfdiff)
        _, mbc_thresh_mask = cv2.threshold(self._mfdiff, 0, 255, cv2.THRESH_BINARY)

        # Optical flow for MBC yields better accuracy with non-blurred frame using current parameters
        flow = self.dis_optflow.calc(prev_frame, frame, None)
        mag = cv2.magnitude(flow[...,0], flow[...,1]).astype(np.float32, copy=False)
        ang = cv2.phase(flow[...,0], flow[...,1], angleInDegrees=False).astype(np.float32, copy=False)
        np.copyto(self._magnitude, mag)
        np.copyto(self._angle, ang)

        # Convert mask to 0/1 float in preallocated tmp buffer
        np.divide(mbc_thresh_mask, 255.0, out=self._tmp_float_mask)
        # Compute mag_t into magnitude_mask in-place
        np.multiply(self._magnitude, self._tmp_float_mask, out=self._magnitude_mask)

        # FFT using numpy.fft, could try pyfftw for further optimization
        f_transform = np.fft.fft2(self._magnitude_mask)
        f_filtered = f_transform * self.gaussian_filter
        f_ishift = np.fft.ifftshift(f_filtered)
        fft_motion_mask = np.abs(np.fft.ifft2(f_ishift))

        # Percentile via partition, faster than full sort
        flat = fft_motion_mask.ravel()
        p_percent = self.params.T_FFTR if self._roi else self.params.T_FFTB
        k = int(np.floor(p_percent / 100.0 * flat.size))
        k = max(0, min(flat.size - 1, k))
        p_val = np.partition(flat, k)[k]
        np.greater(fft_motion_mask, p_val, out=self._mbc_fft_mask)
        self._mbc_fft_mask *= 255

        # Apply masks without creating temporaries
        mask01 = (self._mbc_fft_mask // 255).astype(self._magnitude.dtype, copy=False)
        np.multiply(self._magnitude, mask01, out=self._magnitude)
        self._magnitude[frame > self.params.T_HIGH] = 0

        # Final thresholding/morphological operations
        mean_mag = float(self._magnitude.mean())
        std_mag = float(self._magnitude.std())
        mag_lambda = mean_mag + self.params.LAMBDA * std_mag
        mbc_mask_bool = (self._magnitude > mag_lambda) & (self._magnitude > self.params.T_STATIC)
        np.copyto(self._mbc_final_mask, (mbc_mask_bool.astype(np.uint8) * 255))
        mbc_mask = cv2.morphologyEx(self._mbc_final_mask, cv2.MORPH_OPEN, self.params.KERNEL)
        mbc_mask = cv2.morphologyEx(mbc_mask, cv2.MORPH_CLOSE, self.params.KERNEL)
        np.copyto(self._mbc_final_mask, mbc_mask)

        # Extract contours from final MBC mask
        contour_objects = self._get_contours()

        params = self.params
        options = self.options
        roi = self._roi
        manager = self.manager
            
        if contour_objects and not manager.empty():
            # Build contour arrays
            M = len(contour_objects)
            cont_centers = np.empty((M, 2), dtype=np.float32)
            for i, c in enumerate(contour_objects):
                cont_centers[i, 0] = float(c.center[0])
                cont_centers[i, 1] = float(c.center[1])

            # Build OFC list and parallel id list
            ofc_items = list(manager.items())
            ofc_ids = [item[0] for item in ofc_items]
            ofcs = [item[1] for item in ofc_items]
            N = len(ofcs)
            ofc_centers = np.empty((N, 2), dtype=np.float32)

            for j, ofc in enumerate(ofcs):
                ofc_centers[j, 0] = float(ofc.center[0])
                ofc_centers[j, 1] = float(ofc.center[1])

            # Compute pairwise distances between contour and OFC centers
            diff = cont_centers[:, None, :] - ofc_centers[None, :, :]   
            dists = np.hypot(diff[..., 0], diff[..., 1])   

            M, N = dists.shape
            T = params.T_TRACK  

            pairs = [(i, j, float(dists[i, j])) for i in range(M) for j in range(N)]
            pairs.sort(key=lambda x: x[2])  # sort by distance, ascending

            cont_assigned = [False] * M
            ofc_assigned = [False] * N

            # Initialize defaults for contour objects
            for c in contour_objects:
                c.closest_id = None
                c.closest_distance = float('inf')

            # Greedy assignment of contours to OFCs based on sorterd distance list, ensure 1:1 match 
            for i, j, dist in pairs:
                if dist > T:
                    break
                if not cont_assigned[i] and not ofc_assigned[j]:
                    cont_assigned[i] = True
                    ofc_assigned[j] = True
                    contour_objects[i].closest_id = ofc_ids[j]
                    contour_objects[i].closest_distance = dist

        # Process contours (and their respective OFC) to update, analyze/correct shifts
        for c in contour_objects:
            # Creation if communication isn't active and contour is too far from any OFC
            if (not roi) and (c.closest_distance > params.T_TRACK):
                self.manager.create(center=c.center, mag=c.magnitude, angle=c.angle, start_frame=0)
                continue

            if c.closest_distance <= params.T_TRACK:
                ofc_id = c.closest_id
                ofc = manager[ofc_id]

                # Smooth noisy centers
                if c.closest_distance > (params.T_TRACK / 2):
                    smoothed_center = ((ofc.center[0] + c.center[0]) / 2.0, (ofc.center[1] + c.center[1]) / 2.0)
                else:
                    smoothed_center = c.center

                # Update OFC and KF state 
                ofc.update_measure(center=smoothed_center, mag=c.magnitude, theta=c.angle)

                # Sum of angle differences for shift detection
                theta_delta_len = len(ofc.theta_delta_history)
                if theta_delta_len > 0:
                    diff_sum = sum(ofc.theta_delta_history)  
                else:
                    diff_sum = 0

                # Sum of recent angles to check for small oscillations and reset theta delta history
                if len(ofc.angle_sum_history) > 1:
                    angle_sum = sum(ofc.angle_sum_history)
                else:
                    angle_sum = math.inf

                if abs(angle_sum) < params.T_EPS:
                    ofc.theta_delta_history.clear()

                fh = ofc.frame_history
                sh = ofc.shift_history

                # Ignore shifts that happen right after another (unless the last shift is already the same direction)
                # also, adjust shift history based on this angle (so we get a more 'straight' angle in the event of a shift that is fragmented across frames)
                # This assumes shifts do not occur within 1 frame of each other
                if ofc.ignore_shifts and len(fh.sdelim) > 1:
                    # Should always have at least one shift in history, but check anyways
                    if len(sh.sdelim) > 0:
                        # Resume looking for shifts if moving in a simialr direction of the last shift
                        if (util.angular_difference(sh.sdelim[-1], fh.sdelim[-1])) < params.T_EPS:
                            # Correct shift history angle for TC signal
                            if options.VERBOSE and ofc.is_active:
                                print(f"---Correcting last shift {sh.sdelim[-1]} -> {fh.sdelim[-1]}")
                            sh.sdelim[-1] = fh.sdelim[-1]                            
                            ofc.ignore_shifts = 0

                    if ofc.ignore_shifts == 2:
                        ofc.theta_delta_history.clear()
                        ofc.ignore_shifts -= 1

                    # Can resume looking for shifts if we are 'aligned'
                    if (util.angular_difference(fh.sdelim[-2], fh.sdelim[-1])) < params.T_EPS:
                        ofc.ignore_shifts = 0

                # Shift detection and handling
                if (ofc.ignore_shifts < 2) and (diff_sum >= params.T_DELIM):
                    # Reset ignore flag
                    ofc.ignore_shifts = 2
                    
                    # Since shifts are detected after changin directions, we need to adjust magnitude and center
                    # Use the 2nd to last center/magnitude (as the last one will be where this shift was DETECTED, meaning the movement has already occurred)
                    corrected_index = 1

                    # KF prediction for small gaps; however, when movement stops this is still considered a 'gap'
                    # Therefore, we should ignore predictions that happen when there is no movement,
                    # as there is no need to fill a gap when there should have been no movement
                    # We do this by checking when the kf prediction occured w.r.t. the most recent shift (i.e. if it was one frame before)
                    if len(ofc.frame_history.kf_predict) > 2:
                        if ofc.frame_history.kf_predict[-2] == True:
                            kf_adjusted = ofc.frame_history.smag[-2] - ofc.frame_history.smag[-3]
                            ofc.frame_history.smag[-1] -= kf_adjusted
                            ofc.frame_history.smag[-2] -= kf_adjusted

                    corrected_center = ofc.frame_history.center[-(corrected_index+1)]
                    ofc.center = corrected_center
                    corrected_shift_magnitude = ofc.frame_history.smag[-(corrected_index+1)]
                        
                    # Add current shift guess, will be corrected next loop iteration if there are multiple frames during the act of shifting 
                    ofc.add_shift(center=corrected_center, rho=corrected_shift_magnitude, theta=ofc.frame_history.sdelim[-1], frame_n=frame_count - ofc.last_frame_shift)
                    ofc.last_frame_shift = frame_count

                    if ofc.is_active:
                        if ofc.active_shift_count == 1:
                            # Estimate motion unit using true radius 
                            # This is more stable than the original method as there are more frames to accurately predict the radius magnitude
                            # Rather than estimating based on several ~1/3 radius magnitudes 
                            self._lvu = ((params.PSI) * ofc.frame_history.smag[-(corrected_index+2)])
                            if options.VERBOSE:
                                print(f"*Dynamically estimated LVU magnitude: {self._lvu}*")

                        if options.VERBOSE and self._lvu > 0:
                            change_color("Magenta")
                            print(f"### SHIFT DETECTED: LVU = {util.get_encoding(corrected_shift_magnitude, self._lvu)}; smag = {corrected_shift_magnitude}; sdelim = {ofc.shift_history.sdelim[-1]}*")
                            clear_color()

                        # Ignore first 2 shifts (from center of window to top, then from top to first symbol)
                        if ofc.active_shift_count > 1:
                            # Ignore shifts that point towards the origin in the final message (H vs. H_m)
                            if not ofc.origin_pointing:
                                ofc.origin_pointing = util.is_facing(ofc.center[0], ofc.center[1], ofc.sdelim, self._origin[0], self._origin[1])

                            # Valid shift is found, get its encoding using adjusted rho and estimated LVU
                            if not self._completed or not ofc.origin_pointing:
                                # LVUs must be > 0
                                check = util.get_encoding(corrected_shift_magnitude, self._lvu)
                                
                                if check > 0:
                                    symbol = check

                                    # Append for real-time onscreen LVU display
                                    if options.DRAW and options.DISPLAY:
                                        self._onscreen_encoding.append((symbol, ofc.center[0], ofc.center[1], ofc.sdelim))
                                    self.message.append(symbol)

                                    if options.VERBOSE:
                                        print(f"Symbol: {symbol}")

                            # Count first shift towards origin, ignore the rest 
                            if ofc.origin_pointing:
                                self._completed = True

                        ofc.active_shift_count += 1

                    # Clear angle diff/sum tracking lists
                    ofc.theta_delta_history.clear()
                    ofc.angle_sum_history.clear()
                    # Update magnitude and history magnitude by resetting magnitude to most recent rho
                    ofc.smag = ofc.frame_history.smag[-1] - ofc.frame_history.smag[-2] 
                    ofc.frame_history.smag[-1] = ofc.smag
                    ofc.shift_history.smag[-1] = ofc.smag
                    
                if options.VERBOSE and ofc.is_active:
                    print(ofc)

        # Check for toggling and post-process ofcs, including KF prediction correction and clean-up
        for obj_id, ofc in self.manager.items():
            ofc.last_updated += 1

            # Missed frame, fill in missing magnitude with average (not center), capped at 10 frames
            if (ofc.last_updated > 1) and (ofc.last_updated < self.params.T_EXP):
                ofc.update_predict()

            # Add garbage collection here to save processing time and not require an additional items() loop
            removed = self.manager.garbage_collect(ofc, self.params.T_EXP)
            
            # Skip rest of processing if the object is set to be removed
            if removed:
                if options.VERBOSE:
                    print(f"Removing timed-out OFC {obj_id}, last updated more than {self.params.T_EXP} frames ago")
                # End transmission if the active object timed out
                if ofc.is_active:
                    change_color("red")
                    print(f"****** {self.__class__.__name__} TIMED OUT ******")
                    clear_color()
                    self._completed = False
                    self._terminate_communications(roi_handler, frame_count) 
                    return symbol
                continue

            # Ignore non-active TC signals while communicating
            if (self._roi and not ofc.is_active):
                continue

            # Check TC only if we have enough shifts in shift_history deque
            if ((len(ofc.shift_history.center) > self.params.SHIFT_HISTORY_LEN - 1)):
                # Returns (approximate origin, approximate radius) for ROI if found; None otherwise
                roi_data = self._toggle_detector(ofc)

                # TC signal found
                if roi_data:
                    comm_origin, pixel_radius = roi_data[0], roi_data[1]
                    comm_radius = pixel_radius * (self.params.RADIUS / self.params.RADIUS_RATIO)

                    # Inactive, compute ROI and switch to active
                    if not ofc.is_active:
                        # Minimum bound for small radii (tuned for 5m)
                        if comm_radius < self.params.MIN_COMM_RADIUS:
                            comm_radius = self.params.MIN_COMM_RADIUS

                        # Maximum bound for large radii (tuned for 1m)
                        if comm_radius > self.params.MAX_COMM_RADIUS:
                            comm_radius = self.params.MAX_COMM_RADIUS    

                        # Attempts to construct a valid ROI, sets self._roi to (x1, y1, x2, y2) on success, None if failure
                        self._roi = roi_handler.construct_roi(idx=self.mode_id, frame=frame, origin=comm_origin, radius=comm_radius)

                        if self._roi:
                            # Needed for checking origin pointing at end of TC signal for MBC
                            self._origin = comm_origin
                            self._begin_communications(ofc, frame_count)
                    # Active, end communications and return final symbol
                    else:
                        self._completed = False
                        self._terminate_communications(roi_handler, frame_count)
                        return symbol

                    # Clear shift frame_history and angle differences
                    ofc.reset_shift_history()
                    ofc.theta_delta_history.clear()

        # Remove outdated objects, return current encoded symbol
        manager.recycle()
        return symbol
    
    def _toggle_detector(self, ofc):

        pts = ofc.shift_history.center

        # Need 7 shift points
        if len(pts) < len(self.params.TC):
            return None

        frames = ofc.shift_history.frames

        # Exit if not active and shifts are occuring too fast 
        if (not ofc.is_active) and (sum(frames) / len(frames) < 2.5):
            return None

        thetas = ofc.shift_history.sdelim
        TC = self.params.TC
        T_TC = self.params.T_TC
        PI = math.pi
        TWO_PI = 2.0 * PI

        # Angle-check: compute minimal absolute angular difference in [-pi, pi]
        # diff = abs(((p - tc + pi) % (2*pi)) - pi)
        for i, p in enumerate(thetas):
            tc = TC[i]
            diff = abs(((p - tc + PI) % TWO_PI) - PI)
            if diff > T_TC:
                return None

        # Shift points to use for ROI radius/center
        top, left, bottom, right = pts[0], pts[2], pts[4], pts[6]

        # Take average center of points
        n = len(pts)
        sx = 0.0
        sy = 0.0
        for px, py in pts:
            sx += px
            sy += py
        avg_x = sx / n
        avg_y = sy / n
        approx_center = (avg_x, avg_y)

        # Check if TC is too close to extreme edges of frame
        b0, b1, b2, b3 = self._comm_bounds
        if avg_x > b0 or avg_x < b1 or avg_y < b2 or avg_y > b3:
            return None

        # Approximate radius using 4 points
        left_to_right = math.hypot(left[0] - right[0], left[1] - right[1])
        top_to_bottom = math.hypot(top[0] - bottom[0], top[1] - bottom[1])
        # Divide by 2 for diameter, 4 for radius
        approx_radius = (left_to_right + top_to_bottom) / 2

        return (approx_center, approx_radius)