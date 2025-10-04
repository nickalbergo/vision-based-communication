# Nick Albergo
# Objects and OFC methods used for MBC
from typing import Optional
from collections import deque
import numpy as np

import utils.helpers as util
from core.vbc_entities import ObjectManagerFactory, VBCObject
from core.history import FrameHistory

class OFCManagerFactory(ObjectManagerFactory):
    def create(self, center: tuple, mag: float, angle: float, start_frame: int, **overrides):
        params = dict(center=center, mag=mag, angle=angle, start_frame=start_frame, **overrides)
        return super().create(OpticalFlowContour, **params)

class OpticalFlowContour(VBCObject):
    # For checking consecutive angles
    default_angle_sum_history_len: int = 2

    def __init__(
        self,
        center: tuple,
        mag: float,
        angle: float,
        start_frame: int,
        pvar: float,
        mvar: float,
        shift_history_len: int, 
        text_color: str,
        reset_color: str,
        frame_history_len: int,
        theta_delta_history_len: int,
        angle_sum_history_len: Optional[int] = None,
        **kwargs
    ):
        super().__init__(center=center, smag=mag, sdelim=angle, start=start_frame, shistory_len=shift_history_len, text_color=text_color, reset_color=reset_color)

        # Initialize auxiliary MBC histories 
        angle_sum_history_len = angle_sum_history_len if angle_sum_history_len is not None else self.__class__.default_angle_sum_history_len
        self.angle_sum_history = deque(maxlen=angle_sum_history_len)
        self.theta_delta_history = deque(maxlen=theta_delta_history_len)
        self.frame_history = FrameHistory.make(frame_depth=frame_history_len)

        # Debug
        self.old_center = center
        self.old_mag = mag
        self.current_mag = mag

        # Add current data to frame history
        self._update_frame_history(used_kf=False)

        # Initialize Kalman filter
        self._kf = util.init_kf(1, pvar, mvar)
        of_vector = [mag * np.cos(angle), mag * np.sin(angle)]   
        initial_state = np.array([center[0], center[1], 0, 0, of_vector[0], of_vector[1]]).reshape(6, 1)
        self._kf.x = initial_state

        # Once we have started moving towards ROI center again, used to ignore shifts during ending TC signal
        self.origin_pointing = False
        # Tracking number of active shifts during communication
        self.active_shift_count = 0
        # Last frame where a shift occured
        self.last_frame_shift = start_frame
        # For 'realligning' after a shift, we ignore up until we get consecutive consistent angles
        # The integer is used as a state tracker in lieu of using 2 separate flags
        # 0 is no ignore, which is set when we are alligned, otherwise decrement and clear theta delta history
        self.ignore_shifts = 2

    # Update OFC shift history
    def add_shift(self, center: tuple, rho: float, theta: float, frame_n: int):
        super().add_shift(center=center, smag=rho, sdelim=theta, frame_n=frame_n)
                  
    # Update OFC history by adding most recent measurements
    def _update_frame_history(self, used_kf: bool):
        # Tracks the last 2 angles to check if we have oscillating movement (replaces the angle variance check)
        self.angle_sum_history.append(self.sdelim)

        angle_difference = 0
        if len(self.frame_history.sdelim) > 0:
            angle_difference = util.angular_difference(self.frame_history.sdelim[-1], self.sdelim)
        # Ignore angles delta of 0
        if angle_difference > 0:
            self.theta_delta_history.append(angle_difference)

        self.frame_history.center.append(self.center)
        self.frame_history.sdelim.append(self.sdelim)
        self.frame_history.smag.append(self.smag)
        self.frame_history.kf_predict.append(used_kf)

    # Update constantly with most recent contour until exiting first contour loop
    def update_measure(self, center: tuple, mag: float, theta: float): 
        #self.frames_since_update = 0
        self.old_center = self.center
        self.old_mag = self.current_mag
        self.current_mag = mag

        # Update KF and use internal state to update center (first two variables)
        self._update_kf(center, mag, theta)
        state = self._get_kf_state()
        self.update_all(center=state[:2], smag=(self.smag+mag), sdelim=theta, last_updated=0)
        self._update_frame_history(False)

    # Send measurement to KF and update its internal state
    def _update_kf(self, center: tuple, mag: float, theta: float):
        new_optical_flow = [mag * np.cos(theta), mag * np.sin(theta)]   

        # Update the state transition matrix A to incorporate the change in the center
        self._kf.F[:2, 2:4] = np.eye(2)
        
        # Create the measurement vector
        measurement = np.array([center[0], center[1], new_optical_flow[0], new_optical_flow[1]]).reshape(4, 1)
        
        # Perform Kalman filter prediction and update
        self._kf.predict()
        self._kf.update(measurement)

    # Used for updating magnitude in the event of lost tracking via KF
    def update_predict(self):
        self._kf.predict()
        state = self._get_kf_state()
        # Theoretically could be used for occlusion, but introduces more error; we only want to fill in the magnitude gaps to better estimate LVU
        # kf_center = state[:2]
        # kf_theta = np.arctan2(state[5], state[4])
        kf_magnitude = np.sqrt(state[4]**2 + state[5]**2)

        # Do not update frames_since_update, as we are filling in missing information and have no detected the OFC 
        self.update_all(smag=(self.smag+kf_magnitude))
        self._update_frame_history(True)

    def _get_kf_state(self):
        return self._kf.x.flatten()
