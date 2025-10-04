# Nick Albergo
# dataclasses for tracking data across multiple frames for objects
from collections import deque
from dataclasses import dataclass
from typing import Optional

# Tracks main data for shifts within VBC object, including:
# - Shift magnitude
# - Center of where shift occurs
# - Shift delimiter value
# - (Optionally, only used by MBC) frames between shifts
@dataclass
class ShiftHistory:
    center: deque
    smag: deque
    sdelim: deque
    frames: Optional[deque] = None  

    @classmethod
    def make(cls, maxlen: int, *, include_frames=True):
        return cls(
            smag=deque(maxlen=maxlen),
            center=deque(maxlen=maxlen),
            sdelim=deque(maxlen=maxlen),
            frames=deque(maxlen=maxlen) if include_frames else None,
        )

# Tracks frame-by-frame data for MBC objects to allow for correction, including:
# - Center of object
# - Current smag of object
# - current sdelim of object
# - Whether or not KF was used to predict missing information
@dataclass
class FrameHistory:
    center: deque
    smag: deque
    sdelim: deque
    kf_predict: deque

    @classmethod
    def make(cls, frame_depth=3):
        return cls(
            center=deque(maxlen=frame_depth),
            smag=deque(maxlen=frame_depth),
            sdelim=deque(maxlen=frame_depth),
            kf_predict=deque(maxlen=frame_depth)
        )