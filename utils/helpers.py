# Nick Albergo
# Various helper functions 
import numpy as np
import math 
import cv2
from filterpy.kalman import KalmanFilter

# For ignoring TC signal shifts as part of the final message for MBC (fov is the tolerance for being considered facing the origin)
def is_facing(x: np.float64, y: np.float64, theta: float, x2: np.float64, y2: np.float64, fov=math.pi/6):
    # bearing to target
    phi = math.atan2(y2 - y, x2 - x)
    # wrap difference to [-pi,pi]
    delta = (phi - theta + math.pi) % (2*math.pi) - math.pi
    # if within half‑field‑of‑view
    return abs(delta) <= fov

# Kalman Filter initialization
def init_kf(dt: float, state_variance: float, measurement_variance: float) -> KalmanFilter:
    kf = KalmanFilter(dim_x=6, dim_z=4)
    
    # State transition matrix (A)
    kf.F = np.array([
        [1, 0, dt,  0, 0,  0],
        [0, 1,  0, dt, 0,  0],
        [0, 0,  1,  0, 0,  0],
        [0, 0,  0,  1, 0,  0],
        [0, 0,  0,  0, 1,  0],
        [0, 0,  0,  0, 0,  1],
    ])
    
    # Measurement function (H)
    kf.H = np.array([
        [1, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0],
        [0, 0, 0, 0, 1, 0],
        [0, 0, 0, 0, 0, 1],
    ])
    
    # Initial state
    kf.x = np.zeros((6, 1))
    # Initial state covariance (P)
    kf.P = np.eye(6)
    # Process noise covariance (Q)
    kf.Q = state_variance * np.eye(6)
    # Measurement noise covariance (R)
    kf.R = measurement_variance * np.eye(4)

    return kf

# Draws arrows on provided frame showing magnitude/angle for OFC
def draw_arrow(frame: np.ndarray, center: tuple, angle, magnitude: float, color=(0, 255, 0), thickness=3):
    m = magnitude / 2
    endpoint_x = round(center[0] + (10+25*m) * np.cos(angle))
    endpoint_y = round(center[1] + (10+25*m) * np.sin(angle))
    cv2.arrowedLine(frame, tuple(center), (endpoint_x, endpoint_y), (0,0,0), thickness+2, tipLength=0.1)  # Black outline
    cv2.arrowedLine(frame, tuple(center), (endpoint_x, endpoint_y), color, thickness, tipLength=0.1)

# Absolute difference between 2 angles, in radians
def angular_difference(angle1: float, angle2: float):
    return min(abs(angle2 - angle1), 2 * math.pi - abs(angle2 - angle1))

# Returns number of LVU in a symbol given a shift magnitude of rho and the value of 1 LVU
def get_encoding(rho: float, base_lvu: float): 
    return round(rho / base_lvu) 

# Checks whether the frame is larger than 640x480
# Parameters are tuned for 640x480 (4:3 aspect ratio)
def requires_downsample(frame: np.ndarray) -> bool:
    if frame.shape[0] != 480 or frame.shape[1] != 640:
        return True
    return False