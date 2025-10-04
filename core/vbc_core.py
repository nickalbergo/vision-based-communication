# Nick Albergo
# Processes frames in a video and calls respective communication algorithms (depending on enabled mode) on those frames
# Responsible for initialization of core algorithm elements, providing the correct gray frame to VBC, calling VBC draw functions, and collecting statistics
import cv2
import numpy as np
from typing import Callable, Optional

from core.roi_handler import ROIHandler
from utils.helpers import requires_downsample
from mbc.mbc import MBC
from lbc.lbc import LBC
from interpreter.atn import ATN

cv2.setUseOptimized(True)

# Main class to initialize VBC algorithms, call them/their draw functions, show main display, and pass data to driver
# As this is the main processing loop, VBC main processing functions are called from list iteration
# in lieu of a dictionary to circumvent hash table lookup
class VBCProcessor():
    def __init__(self, mparams, lparams, options, on_communication_end: Optional[Callable[[str, list, list, float, float, str], None]] = None):
        # Parameters for image processing, MBC, and LBC
        self.mparams = mparams
        self.lparams = lparams
        self.options = options
        # Callback to get data if more than one message is sent during video stream
        self.on_communication_end = on_communication_end

        # For keeping track of mode names
        self.modes = 0
        # Used with data anaylzer
        self.mode_names = []

        # Track ROIs to optimize when we need certain slices of the current frame
        self.roi_handler = ROIHandler()

        # Algorithm-running objects and their corresponding final encoding
        self.vision_based_communication = []

        # Augmented Transition Network for decoding, one per VBC
        self.atns = []

        # Current decoded symbols per VBC to display onscreen
        self.current_decoded = []

        # Final averaged FPS
        self.total_fps = 0
        # Current FPS
        self._current_fps = 0

        # For writing video output
        self._video_out = None

        # Register and initialize VBC objects
        if options.MBC:
            mbc = self._register_mode(mode=MBC, params=mparams, options=options)
            self.vision_based_communication.append(mbc)
        if options.LBC:
            lbc = self._register_mode(mode=LBC, params=lparams, options=options)
            self.vision_based_communication.append(lbc)

    # Registers mode under given mode name with parameters/options with VBCrocessor and ROIHandler, returns VBC object
    def _register_mode(self, mode, **kwargs):
        self.roi_handler.register_mode()
        vbc_obj = mode(mode_id=self.modes, **kwargs)
        self.modes += 1
        self.mode_names.append(vbc_obj.__class__.__name__)
        # Optionally pass mode name to search for "{mode_name}_language.yaml" file in interpreter directory
        atn = ATN()
        self.atns.append(atn)
        return vbc_obj

    # Called when running tests on multiple files to reset VBC statistics and messages
    def _reset(self, mode_id: int):
        self.vision_based_communication[mode_id].reset()
        self.atns[mode_id].reset()
        self.current_decoded[mode_id] = ""
        
    # Create OF object, pre-processes frames, and passes respective data to MBC/VBC for further analysis
    # video_path can be string (for files) or int (for camera index)
    def run_vbc(self, video_path):
        cap = cv2.VideoCapture(video_path)
        ret, frame1 = cap.read()
        
        if type(video_path) == int and not ret:
            raise RuntimeError(f"No camera was found at index {video_path}")

        # Parameter tuning (especially for optical flow) performed for 640x480 resolution (4:3 aspect ratio)
        if requires_downsample(frame1):
            frame1 = cv2.resize(frame1, (640, 480), interpolation=cv2.INTER_AREA)

        DISPLAY = self.options.DISPLAY
        DRAW = self.options.DRAW
        DEBUG = self.options.DEBUG
        RECORD = self.options.RECORD
        VERBOSE = self.options.VERBOSE
        debug_frame = None

        if RECORD:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
            if type(video_path) == str:
                if "/" in video_path:
                    self._video_out = cv2.VideoWriter(f"{video_path.split('/')[-1].split('.')[0].strip()}-output.mp4", fourcc, 30, (frame1.shape[1], frame1.shape[0]))
                else:
                    self._video_out = cv2.VideoWriter(f"{video_path.split('.')[0].strip()}-output.mp4", fourcc, 30, (frame1.shape[1], frame1.shape[0]))
            else:
                self._video_out = cv2.VideoWriter(f"camera{video_path}-output.mp4", fourcc, 30, (frame1.shape[1], frame1.shape[0]))

        prev_gray = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)

        # Preallocate/initialize frame-based objects
        for vbc in self.vision_based_communication:
            vbc.preallocate_frames(prev_gray)

        # Current frame number
        frame_count = 0
        # Frames since last FPS update for debugging
        fps_frames = 0
        # For current and final FPS
        current_time = cv2.getTickCount()
        start_time = cv2.getTickCount()
        # Where FPS is displayed on debug frame
        fps_location = (int(frame1.shape[0] * 0.05), int(frame1.shape[0] * 0.95))

        # Where current symbol is displayed on debug frame, per VBC
        symbol_location = []
        start_ratio_y = .85
        
        for vbc in self.vision_based_communication:
            symbol_location.append((int(frame1.shape[0] * 0.60), int(frame1.shape[0] * start_ratio_y)))
            start_ratio_y += 0.1
            self.current_decoded.append("")

        # Pointers to current and previous frames so we can select the correct frame based on ROI for which VBC mode is running
        current_frame = None
        previous_frame = prev_gray

        while True:
            ret, frame2 = cap.read()

            if not ret:
                break
            
            # Frame is 
            if requires_downsample(frame1):
                frame2 = cv2.resize(frame1, (640, 480), interpolation=cv2.INTER_AREA)

            # For writing to screen 
            if DISPLAY and DRAW:
                debug_frame = frame2.copy() 
            
            # Check if we need to convert full gray frame
            if not self.roi_handler.all_rois_ready():
                gray = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

            for idx, vbc in enumerate(self.vision_based_communication):
                # Pointer to outer frames so VBCs don't interfere with each other
                roi_flag = False
                current_frame = gray
                previous_frame = prev_gray
                roi_buffer = self.roi_handler.get_roi(idx, frame2)    
                
                # Use ROI if it is ready
                if roi_buffer:
                    roi_flag = True
                    current_frame = roi_buffer.roi_gray

                    if roi_buffer.prev_roi is not None:
                        previous_frame = roi_buffer.prev_roi
                
                    # Draw ROI
                    if DISPLAY and DRAW:
                        cv2.rectangle(debug_frame, (int(roi_buffer.coords[0]), int(roi_buffer.coords[1])), (int(roi_buffer.coords[2]), int(roi_buffer.coords[3])), (0, 0, 255), 1) 

                # Switching from normal <-> ROI requires resetting previous frame to match shapes
                if current_frame.shape != previous_frame.shape:
                    vbc.preallocate_frames(current_frame, reset=True)
                    if self.roi_handler.rois[idx]:
                        previous_frame = self.roi_handler.set_prev(idx, previous_frame)

                # Run VBC for current mode
                # Leave blurring up to individual VBC objects
                ts = cap.get(cv2.CAP_PROP_POS_MSEC)  
                symbol = vbc.process_frame(previous_frame, current_frame, debug_frame, frame_count, ts, self.roi_handler)

                if symbol:
                    printable_symbol = self.atns[idx].interpret(symbol)
                    
                    if printable_symbol:
                        self.current_decoded[idx] = self.atns[idx].message[-1]

                    if VERBOSE:
                        print(vbc.text_color, end="")
                        print(f"{vbc.__class__.__name__}: {self.atns[idx].message}")
                        print(vbc.reset_color, end="")

                if DISPLAY and DRAW:
                    # Draw onto debug frame
                    vbc.draw(debug_frame) 
                    # Display current symbol in bottom right of frame
                    if roi_buffer:
                            cv2.putText(debug_frame, f'{vbc.__class__.__name__}: {self.current_decoded[idx]}', symbol_location[idx], cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,0), 3)
                            cv2.putText(debug_frame, f'{vbc.__class__.__name__}: {self.current_decoded[idx]}', symbol_location[idx], cv2.FONT_HERSHEY_SIMPLEX, 1, vbc.params.DRAW_COLOR, 2)

                if roi_buffer and roi_buffer.prev_roi is not None:
                    np.copyto(roi_buffer.prev_roi, current_frame)

                # ROI removed from process_frame, reset 
                if roi_flag and not self.roi_handler.roi_ready(idx):
                    gray = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
                    vbc.preallocate_frames(gray, reset=True)

                    # Communication ended, send data is ready to caller
                    mode_name = vbc.__class__.__name__
                    mode_color = vbc.text_color
                    encoded_message = vbc.message
                    decoded_message = self.atns[idx].message
                    # Note: individual contributions to frame rate are not calculated independently
                    base_fps = vbc.base_fps
                    roi_fps = vbc.roi_fps

                    if self.on_communication_end:
                        try:
                            self.on_communication_end(mode_name, encoded_message, decoded_message, base_fps, roi_fps, mode_color)
                        except Exception as exc:
                            print("on_communication_end callback raised: ", exc)
                            
                        self._reset(vbc.mode_id)

            if not self.roi_handler.all_rois_ready():
                np.copyto(prev_gray, gray)
                    
            # FPS debug
            if DISPLAY and DRAW:
                end_time = cv2.getTickCount()
                time_elapsed = (end_time - current_time) / cv2.getTickFrequency()
                if time_elapsed > 1:
                    current_time = end_time
                    self._current_fps = fps_frames / time_elapsed
                    fps_frames = 0
                cv2.putText(debug_frame, f'FPS: {self._current_fps:.2f}', fps_location, cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                fps_frames +=1

            frame_count += 1

            # Display the base frame and (if draw is on) the frame that is drawn on
            if DISPLAY:
                if DRAW:
                    bar_width = 10 
                    channels = frame2.shape[2] if frame2.ndim == 3 else 1
                    bar = np.ones((frame2.shape[:2][0], bar_width, channels), dtype=frame1.dtype) * 255
                    combined = np.hstack((frame2, bar, debug_frame))
                    cv2.imshow("Display", combined)
                else:
                    cv2.imshow("Display", frame2)

                key = cv2.waitKey(1) & 0xFF

                # Debug runs one frame at a time, per key press (pressing 'd' toggles debug)
                if DEBUG:
                    key = cv2.waitKey(0) & 0xFF

                if key == ord('q'):
                    break

                if key == ord('d'):
                    DEBUG = not DEBUG
                    
            if RECORD:
                if DRAW:
                    self._video_out.write(debug_frame)
                else:
                    self._video_out.write(frame2)

        # Overall FPS upon termination
        elapsed = (cv2.getTickCount() - start_time) / cv2.getTickFrequency()
        self.total_fps = frame_count / elapsed

        # Terminate any active communication when main loop ends
        for idx, vbc in enumerate(self.vision_based_communication):
            if self.roi_handler.roi_ready(idx):
                mode_name = vbc.__class__.__name__
                mode_color = vbc.text_color
                encoded_message = vbc.message
                decoded_message = self.atns[idx]
                base_fps = vbc.base_fps
                roi_fps = vbc.roi_fps

                if self.on_communication_end:
                    try:
                        self.on_communication_end(mode_name, encoded_message, decoded_message, base_fps, roi_fps, mode_color)
                    except Exception as exc:
                        print("on_communication_end callback raised: ", exc)
                        
                vbc.abort(self.roi_handler, 0)
                self._reset(vbc.mode_id)


        cap.release()
        cv2.destroyAllWindows()