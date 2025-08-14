# state.py
from pydantic import BaseModel, Field
from typing import Literal

Waveform = Literal["sine", "sawtooth", "square", "triangle"]

class OscillatorState(BaseModel):
    enabled: bool = True
    waveform: Waveform = "sawtooth"
    detune_cents: float = Field(0.0, ge=-50.0, le=50.0)
    unison_voices: int = Field(3, ge=0, le=16)
    unison_spread_cents: float = Field(5.0, ge=0.0, le=50.0)
    gain: float = Field(0.5, ge=0.0, le=1.0)

class ADSRState(BaseModel):
    attack_s: float = Field(0.02, ge=0.0, le=2.0)
    decay_s: float = Field(0.2, ge=0.0, le=2.0)
    sustain_level: float = Field(0.6, ge=0.0, le=1.0)
    release_s: float = Field(0.3, ge=0.0, le=5.0)

class SynthState(BaseModel):
    osc1: OscillatorState = OscillatorState()
    osc2: OscillatorState = OscillatorState(waveform="square", detune_cents=7.0)
    adsr: ADSRState = ADSRState()

    def update_param(self, osc_num: int, param: str, value: float):
        """Convenience method to update an oscillator parameter."""
        osc = self.osc1 if osc_num == 1 else self.osc2
        if hasattr(osc, param):
            setattr(osc, param, value)

    def update_adsr(self, param: str, value: float):
        """Convenience method to update an ADSR parameter."""
        if hasattr(self.adsr, param):
            setattr(self.adsr, param, value)
