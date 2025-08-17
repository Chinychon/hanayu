# state.py
from pydantic import BaseModel, Field
from typing import Literal
from audio.wavetables import wavetable_store

Waveform1D = Literal[tuple(wavetable_store.wavetable_1d_names)]
LfoWaveform = Literal["sine", "sawtooth", "square", "triangle"]
FilterType = Literal["Low Pass", "High Pass", "Band Pass"]

class Oscillator1State(BaseModel):
    enabled: bool = True
    morph_x: float = Field(0.0, ge=0.0, le=1.0)
    morph_y: float = Field(0.0, ge=0.0, le=1.0)
    detune_cents: float = Field(0.0, ge=-50.0, le=50.0)
    unison_voices: int = Field(1, ge=1, le=16)
    unison_spread_cents: float = Field(5.0, ge=0.0, le=50.0)
    gain: float = Field(0.5, ge=0.0, le=1.0)
    sub_osc_enabled: bool = False
    sub_osc_gain: float = Field(0.5, ge=0.0, le=1.0)

class Oscillator2State(BaseModel):
    enabled: bool = True
    wave_a: Waveform1D = "Sine"
    wave_b: Waveform1D = "Saw"
    morph: float = Field(0.0, ge=0.0, le=1.0)
    detune_cents: float = Field(7.0, ge=-50.0, le=50.0)
    unison_voices: int = Field(1, ge=1, le=16)
    unison_spread_cents: float = Field(5.0, ge=0.0, le=50.0)
    gain: float = Field(0.5, ge=0.0, le=1.0)
    am_from_osc1: float = Field(0.0, ge=0.0, le=1.0)
    fm_from_osc1: float = Field(0.0, ge=0.0, le=1.0)

class ADSRState(BaseModel):
    attack_s: float = Field(0.02, ge=0.0, le=2.0)
    decay_s: float = Field(0.2, ge=0.0, le=2.0)
    sustain_level: float = Field(0.6, ge=0.0, le=1.0)
    release_s: float = Field(0.3, ge=0.0, le=5.0)
    curve: float = Field(0.5, ge=0.0, le=0.99)
    generation: int = 0

class MorphADSRState(BaseModel):
    enabled: bool = True
    attack_s: float = Field(0.1, ge=0.0, le=2.0)
    decay_s: float = Field(0.5, ge=0.0, le=2.0)
    sustain_level: float = Field(0.8, ge=0.0, le=1.0)
    release_s: float = Field(0.8, ge=0.0, le=5.0)
    curve: float = Field(0.5, ge=0.0, le=0.99)

class FilterState(BaseModel):
    enabled: bool = True
    filter_type: FilterType = "Low Pass"
    cutoff: float = Field(1000.0, ge=20.0, le=20000.0)
    resonance: float = Field(0.5, ge=0.1, le=10.0)
    generation: int = 0

class LFOState(BaseModel):
    enabled: bool = True
    rate_hz: float = Field(1.0, ge=0.01, le=20.0)
    waveform: LfoWaveform = "sine"
    mod_amount: float = Field(0.0, ge=0.0, le=1.0)

class SynthState(BaseModel):
    osc1: Oscillator1State = Oscillator1State()
    osc2: Oscillator2State = Oscillator2State()
    adsr: ADSRState = ADSRState()
    morph_adsr: MorphADSRState = MorphADSRState()
    filter: FilterState = FilterState()
    lfo_filter: LFOState = LFOState()
    lfo_osc1_x: LFOState = LFOState()
    lfo_osc1_y: LFOState = LFOState()
    master_gain: float = Field(0.5, ge=0.0, le=1.0)
    sample_rate: int = 44100
    blocksize: int = 1024
    latency: str = 'low'

    def update_osc_param(self, osc_num: int, param: str, value: any):
        if osc_num == 1:
            self.osc1 = self.osc1.copy(update={param: value})
        else:
            self.osc2 = self.osc2.copy(update={param: value})

    def update_adsr(self, param: str, value: float):
        self.adsr = self.adsr.copy(update={param: value, 'generation': self.adsr.generation + 1})
    
    def update_morph_adsr(self, param: str, value: any):
        self.morph_adsr = self.morph_adsr.copy(update={param: value})

    def update_filter(self, param: str, value: any):
        self.filter = self.filter.copy(update={param: value, 'generation': self.filter.generation + 1})

    def update_lfo_filter(self, param: str, value: any):
        self.lfo_filter = self.lfo_filter.copy(update={param: value})

    def update_lfo_osc1_x(self, param: str, value: any):
        self.lfo_osc1_x = self.lfo_osc1_x.copy(update={param: value})

    def update_lfo_osc1_y(self, param: str, value: any):
        self.lfo_osc1_y = self.lfo_osc1_y.copy(update={param: value})