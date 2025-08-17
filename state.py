# state.py
from pydantic import BaseModel, Field
from typing import Literal

Waveform = Literal["sine", "sawtooth", "square", "triangle"]
FilterType = Literal["Low Pass", "High Pass", "Band Pass"]

class OscillatorState(BaseModel):
    enabled: bool = True
    waveform: Waveform = "sine"
    detune_cents: float = Field(0.0, ge=-50.0, le=50.0)
    unison_voices: int = Field(0, ge=0, le=16)
    unison_spread_cents: float = Field(5.0, ge=0.0, le=50.0)
    gain: float = Field(0.5, ge=0.0, le=1.0)

class ADSRState(BaseModel):
    attack_s: float = Field(0.02, ge=0.0, le=2.0)
    decay_s: float = Field(0.2, ge=0.0, le=2.0)
    sustain_level: float = Field(0.6, ge=0.0, le=1.0)
    release_s: float = Field(0.3, ge=0.0, le=5.0)
    curve: float = Field(0.5, ge=0.0, le=0.99)
    generation: int = 0

class FilterState(BaseModel):
    enabled: bool = True
    filter_type: FilterType = "Low Pass"
    cutoff: float = Field(1000.0, ge=20.0, le=20000.0)
    resonance: float = Field(0.5, ge=0.1, le=10.0)
    generation: int = 0

class SynthState(BaseModel):
    osc1: OscillatorState = OscillatorState()
    osc2: OscillatorState = OscillatorState(waveform="sine", detune_cents=7.0)
    adsr: ADSRState = ADSRState()
    filter: FilterState = FilterState()
    master_gain: float = Field(0.5, ge=0.0, le=1.0)
    # Audio engine config
    sample_rate: int = 44100
    blocksize: int = 1024
    latency: str = 'low'

    def update_osc_param(self, osc_num: int, param: str, value: float):
        osc = self.osc1 if osc_num == 1 else self.osc2
        new_osc_state = osc.copy(update={param: value})
        if osc_num == 1:
            self.osc1 = new_osc_state
        else:
            self.osc2 = new_osc_state

    def update_adsr(self, param: str, value: float):
        new_adsr_state = self.adsr.copy(update={param: value, 'generation': self.adsr.generation + 1})
        self.adsr = new_adsr_state

    def update_filter(self, param: str, value: any):
        new_filter_state = self.filter.copy(update={param: value, 'generation': self.filter.generation + 1})
        self.filter = new_filter_state
