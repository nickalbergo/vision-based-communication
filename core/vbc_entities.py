# Nick Albergo
# Parent classes for managing VBC and storing component data
from cv2 import getTickCount, getTickFrequency
from typing import Any, Optional, Tuple
import numbers 
import numpy as np
import copy
from abc import ABC, abstractmethod

from core.roi_handler import ROIHandler
from core.history import ShiftHistory
from config.config import Options, VBCParamsBase
from utils.colors import bgr_to_ansi, COLOR_MAP, change_color, clear_color

# Parent class for combined VBC manager/factory paradigm, handles all creation/deletion of VBC objects
class ObjectManagerFactory:
    def __init__(self, **kwargs):
        self.active_id = None
        self._objects = {}
        self._available_ids = set()
        self._stale_objects = set()
        self._counter = 0

        # Extra default parameters so we don't have to keep passing configuration parameters to factory create()
        self.defaults = kwargs

    # Get free ID 
    def _alloc_id(self) -> int:
        self._counter += 1
        if self._available_ids:
            return self._available_ids.pop()
        return self._counter

    # Create an instance of a VBCObject using merged defaults, register it,
    # Set an .id` attribute on the object, and return (id, obj).
    def create(self, cls, **overrides) -> Tuple[int, Any]:
        params = {**self.defaults, **overrides}
        obj = cls(**params)
        obj_id = self._alloc_id()
        setattr(obj, "id", obj_id)
        self._objects[obj_id] = obj
        return obj_id, obj

    # Remove specific object by ID
    def _remove(self, obj_id: int) -> Any:
        obj = self._objects.pop(obj_id)
        if obj:
            self._available_ids.add(obj_id)
            self._counter -= 1
            delattr(obj, "id")
        return obj

    # Can use get or overridden [] operator
    def get(self, obj_id: int) -> Optional[Any]:
        return self._objects.get(obj_id)

    def __getitem__(self, obj_id: int) -> Any:
        return self._objects[obj_id] 

    # Get list of (id, obj) 
    def items(self) -> list:
        return list(self._objects.items())

    # Remove all objects and reset, keep default parameter args
    def clear(self):
        self.active_id = None
        self._counter = 0
        self._stale_objects.clear()
        self._objects.clear()
        self._available_ids.clear()

    def num_objects(self) -> int:
        return self._counter
    
    def empty(self) -> bool:
        return not self._counter

    # Checks if object has not been updated in awhile (or are non-active if an object is active) and adds to removal list, by ID
    # Removes active objects using extended lifetime timer (T_EXP * 2) to timeout communications
    # Returns True if object is set to be removed so some processing can be skipped
    def garbage_collect(self, obj, max_lifetime: int, life: numbers.Number=None) -> bool:
        if life is None:
            life = obj.last_updated
        if not obj.is_active:
            if (life > max_lifetime) or (self.active_id is not None):
                self._stale_objects.add(obj.id)
                return True
        # Remove stale ROI in case of failure (allow for longer duration)
        if (obj.is_active) and (life > (max_lifetime * 2)):
            self._stale_objects.add(obj.id)
            return True
        return False

    # Delete objects set to be removed by garbage_collect
    def recycle(self):
        for idx in self._stale_objects:
            self._remove(idx)
        self._stale_objects.clear()

# Parent object for individual VBC objects (MBC, LBC)
# Responsible for holding object data (center, shift magnitude, shift delimiter, when the last update was)
# as well as whether or not the object is actively communicating
class VBCObject:
    def __init__(self, center: tuple, smag: numbers.Number, sdelim: numbers.Number, start: int, shistory_len: int, text_color: str, reset_color: str, include_frames=True):
        self.center = center                # x,y coordinate center of object 
        self.smag = smag                    # mapping from some quantity -> LVU: OF magnitude (MBC) or number of pulses (LBC)
        self.sdelim = sdelim                # quantity denoting a shift: angle (MBC) or pulse time delta (LBC)
        self.last_updated = start           # number of frames (MBC) or time (LBC) since last update
        self.is_active = False              # whether or not this object has signaled TC and is actively communicating
        self.id = None                      # for convenience, set by factory call
        self.text_color = text_color                
        self.reset_color = reset_color 

        # Tracks shift through time
        self.shift_frames = include_frames
        self.shistory_len = shistory_len
        self.shift_history = ShiftHistory.make(maxlen=shistory_len, include_frames=include_frames)

    # Appends relevant shift information to ShiftHistory deques
    def add_shift(self, center: tuple, smag: numbers.Number, sdelim: numbers.Number, frame_n=0):
        self.shift_history.center.append(center)
        self.shift_history.smag.append(smag)
        self.shift_history.sdelim.append(sdelim)
        # Add frames only if they are enabled to shift history
        if self.shift_frames:
            self.shift_history.frames.append(frame_n)

    # Update provided keyword values
    def update_all(self, **kwargs):
        sset = setattr
        for k, v in kwargs.items():
            if v is not None:
                sset(self, k, v)

    # Clear shift history
    def reset_shift_history(self):
        self.shift_history = ShiftHistory.make(maxlen=self.shistory_len, include_frames=self.shift_frames)

    # Used for debugging/verbose mode
    def __repr__(self):
        active = "Active " if self.is_active else ""
        return f"{self.text_color}{active}{self.__class__.__name__} ID: {self.id}{self.reset_color}\nCenter: {self.center}\nShift Magnitude: {self.smag}\nShift Delimiter: {self.sdelim}\n"

# Abstract parent class for MBC/LBC algorithms
# Responsible for initializing managers and running the bulk of the algorithm
class VBC(ABC):
    def __init__(self, mode_id: int, manager: ObjectManagerFactory, params: VBCParamsBase, options: Options):
        self.mode_id = mode_id
        self.manager = manager
        self.options = options
        self.params = params

        self._roi = None                     # ROI set by ROIHandler
        self._comm_bounds = None             # Ignore TC signals outside range to avoid communication being cut off by camera field of view
        
        # Statistics
        self.message = []                   # for convenience, final encoded message
        self.base_fps = 0                   # FPS before ROI 
        self.roi_fps = 0                    # FPS during ROI
        self._fps_frame = 0                 # offset frames when calculating fps
        self._start_time = getTickCount()   # offset time when calculating fps

    # Abstract methods for extracting contours / running the algorithm on a single frame
    @abstractmethod
    def _get_contours(self, *args, **kwargs):
        pass

    @abstractmethod
    def process_frame(self, prev_frame: np.ndarray, frame: np.ndarray, debug_frame: np.ndarray, frame_n: int, time: float, roi_handler: ROIHandler, *args, **kwargs):
        pass

    # Preallocate frames for matrix copying optimization
    @abstractmethod
    def preallocate_frames(self, frame: np.ndarray):
        pass

    # Detect TC signal and proceed with communications
    @abstractmethod
    def _toggle_detector(self, vbco: VBCObject):
        pass

    # Display graphical information
    @abstractmethod
    def draw(self, debug_frame: np.ndarray):
        pass

    # Set color based on parameters, use draw color for text unless text color is provided
    def _set_color(self):
        if self.params.TEXT_COLOR:
            self.text_color = COLOR_MAP.get(self.params.TEXT_COLOR.lower(), "")
        else:
            self.text_color = bgr_to_ansi(self.params.DRAW_COLOR)

        self.reset_color = COLOR_MAP["reset"]

    # Removes ROI from self and updates ROIHandler
    def _clear_roi(self, roi_handler: ROIHandler):
        self._roi = None
        roi_handler.clear_roi(self.mode_id)

    # Begin communications, setting the object to active and gathering base FPS data
    def _begin_communications(self, obj: VBCObject, frames: int):
        self._set_active(obj)
        self._set_fps(frames)
        print(f'*** BEGIN {self.text_color}{self.__class__.__name__}{self.reset_color} TRANSMISSION (ID: {obj.id}) ***')

    # End communications, analyze FPS data, and clean up what we can (keep message and FPS statistics for callback)
    def _terminate_communications(self, roi_handler: ROIHandler, frames: int):
        obj_id = self.manager.active_id
        self._comm_bounds = None
        self.manager.clear()
        self._clear_roi(roi_handler)
        self._set_fps(frames)
        self._reset_frame_statistics(frames)
        print(f"*** END {self.text_color}{self.__class__.__name__}{self.reset_color} TRANSMISSION (ID: {obj_id}) ***")

    # Uses to avoid errors when video stream ends with ROI still constructed, terminates communication but also should be overriden if child requires additional cleanup
    def abort(self, roi_handler: ROIHandler, frames: int):
        change_color("red")
        print(f"***** {self.__class__.__name__} COMMUNICATION TERMINATED BY VBC_CORE *****")
        clear_color()
        self._terminate_communications(roi_handler, frames)

    # Set object to active/not active
    def _set_active(self, obj: VBCObject, active=True):
        self.manager.active_id = obj.id if active else None
        self.manager[obj.id].is_active = active

    # Passes frame resolution so we can calculate extreme edges only once
    def _set_resolution(self, frame: np.ndarray, ratio=0.1):
        right_edge = frame.shape[1] * (1 - ratio)
        left_edge = frame.shape[1] * ratio
        top_edge = frame.shape[0] * ratio
        bot_edge = frame.shape[0] * (1 - ratio)
        self._comm_bounds = (right_edge, left_edge, top_edge, bot_edge)

    def _reset_frame_statistics(self, frames: int):
        self._fps_frame = frames
        self._start_time = getTickCount()

    # Track FPS for before/after ROI, return statistics
    # FPS will be influenced by other VBC (i.e. if MBC ROI is built before LBC, LBC base FPS will be increased)
    def _set_fps(self, frames: int) -> tuple:
        time_elapsed = (getTickCount() - self._start_time) / getTickFrequency()

        # Inverted, since we check for ROI, then get FPS
        if self._roi:
            self.base_fps = frames / time_elapsed
        else:
            self.roi_fps = (frames - self._fps_frame) / time_elapsed
        
        self._fps_frame = frames
        self._start_time = getTickCount()

        return self.base_fps, self.roi_fps

    # Resets remainder of VBC state (after terminating communications) when testing multiple files
    def reset(self):
        self.message.clear()            
        self.base_fps = 0                
        self.roi_fps = 0                   
