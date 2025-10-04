# Nick Albergo
# Configuration file for various tunable parameters
from dataclasses import dataclass, field
import numpy as np
import math
from abc import ABC

# ============================
# Parent Class for Parameters
# ============================
@dataclass
class VBCParamsBase(ABC):
    DRAW_COLOR: tuple       # BGR color code for specific VBC
    TEXT_COLOR: str         # String color code for terminal output (converted to ANSI in helper functions), if None, default to DRAW_COLOR; see colors.py in utils
    TC: list                # ToggleCommunications signal
    SHIFT_HISTORY_LEN: int  # deque size for holding shifts per contour object, needs to be >= number of shifts for TC
    T_EXP: int              # maximum object life time (frames or ms)
    T_DELIM: float          # shift delimiter tolerance (angle: radians for MBC, pulse delta: ms for LBC)
    KERNEL: np.ndarray      # structuring element for morphological operations, using the same shape for both LBC/MBC

# ============================
# DIS Parameters (https://arxiv.org/abs/1603.03590)
# ============================
@dataclass
class DISParams:
    FINEST_SCALE: int = 1
    GD_ITER: int = 33
    PATCH_SIZE: int = 8
    PATCH_STRIDE: int = 3
    DELTA: float = 7.714603470638362
    ALPHA: float = 15.621735173579117
    GAMMA: float = 32.021943653309386
    VR_ITER: int = 2

# ============================
# MBC Parameters
# ============================
@dataclass
class MBCParams(VBCParamsBase):
    DRAW_COLOR: tuple = (255, 0, 0)                    
    TEXT_COLOR: str = None
    TC: list[float] = field(default_factory=lambda: [                           
        math.pi / 2, math.pi, 0, math.pi / 2, -math.pi / 2, 0, math.pi
    ])                     
    SHIFT_HISTORY_LEN: int = 7                                                  
    T_EXP: int = 20                                                           
    T_DELIM: int = 0.75*math.pi/2    
    KERNEL: np.ndarray = field(default_factory=lambda: np.ones((5, 5), dtype=np.uint8)) 
    RADIUS: float = 10.0                                # Expected TC radius in cm                                    
    RADIUS_RATIO: float = 3.0                           # Ratio between TC and communication window
    PSI: float = math.pi / 12                           # Encoding central angle (corresponds to 1 LVU)
    DIS: DISParams = field(default_factory=DISParams)   
    T_FFTB: int = 91                                    # FFT frequency percentile threshold before ROI
    T_FFTR: int = 60                                    # FFT frequency percentile threshold after ROI
    FFT_SIGMA: float = 5.0                              # Gaussian filter standard deviation for FFT
    T_HIGH: int = 165                                   # Static upper bound for pixel intensity
    T_STATIC: float = 0.2                               # Static lower bound for magnitude
    LAMBDA: float = 0.21227188447239584                 # Dynamic lower bound for magnitude
    T_TC: float = 0.65                                  # Angular tolerance for shifts within TC signal to be considered cross pattern
    T_TRACK: int = 60                                   # Maximum tracking distance to match contours with OFCs
    T_AREA: int = 500                                   # Minimum valid contour area
    T_EPS: float = 0.3                                  # Small angle threshold used for detecting oscillations 
    PVAR: float = 0.1                                   # Variance in the process model for KF
    MVAR: float = 1.0                                   # Variance in the measurement model for KF
    FRAME_HISTORY_LEN: int = 10                         # Deque size for tracking previous frames
    ANGLE_DELTA_HISTORY_LEN: int = 3                    # Deque size for holding change in angles, should be >= 3
    MIN_COMM_RADIUS: int = 30                           # Clamped minium ROI
    MAX_COMM_RADIUS: int = 120                          # Clamped maximum ROI
# ============================
# LBC Parameters
# ============================
@dataclass
class LBCParams(VBCParamsBase):
    DRAW_COLOR: tuple = (0, 255, 255)              
    TEXT_COLOR: str = None    
    TC: list[int] = field(default_factory=lambda: [1, 1, 1, 6]) 
    SHIFT_HISTORY_LEN: int = 4 
    T_EXP: int = 1000                                                                   
    T_DELIM: float = 250
    KERNEL: np.ndarray = field(default_factory=lambda: np.ones((5, 5), dtype=np.uint8)) 
    ROI_SIZE: int = 15                                                                  # Desired ROI size for LBC, since it is not dynamically computed
    T_TRACK: float = 10                                                                 # Maximum tracking distance for matching LECs
    T_BRIGHT: int = 220                                                                 # Lower bound threshold for bright pixels in current frame
    T_BRIGHT_DELTA: int = 210                                                           # Same as above, but used with frame difference mask
    T_PULSE: int = 75                                                                   # Minimum time between distinct pulses

# ============================
# Options / Feature Toggles
# ============================
@dataclass
class Options:
    MBC: bool = True        # Run MBC
    LBC: bool = True        # Run LBC
    DISPLAY: bool = True    # GUI
    DRAW: bool = True       # Enables drawing on GUI
    WRITE: bool = False     # Enables writing output statistics to file
    DEBUG: bool = False     # Enables debug mode (one frame at a time, press 'd' to toggle, any other key to step)
    VERBOSE: bool = False   # Additional debugging output
    RECORD: bool = False    # Enables recording of video

# ============================
# Singletons for defaults
# ============================
# Can also import these and override if desired
options = Options()
mbc_params = MBCParams()
lbc_params = LBCParams()