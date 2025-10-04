# Nick Albergo
# Objects used for LBC
from core.vbc_entities import ObjectManagerFactory, VBCObject

class LECManagerFactory(ObjectManagerFactory):
    def create(self, center: tuple, start_time: int, pulses: int=1, pulse_t_delta: float=0, **overrides):
        params = dict(center=center, pulses=pulses, pulse_t_delta=pulse_t_delta, start_time=start_time, **overrides)
        return super().create(LightEmittingContour, **params)

class LightEmittingContour(VBCObject):
    def __init__(
        self,
        center: tuple,
        pulses: int,
        pulse_t_delta: float,
        start_time: int,
        pulse_history_len: int,
        text_color: str,
        reset_color: str,
        **kwargs
    ):
        super().__init__(center=center, smag=pulses, sdelim=pulse_t_delta, start=start_time, shistory_len=pulse_history_len, text_color=text_color, reset_color=reset_color, include_frames=False)

        # For tracking pulses
        self.detected = True
        self.pulsing = True
