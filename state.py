# state.py
from pydantic import BaseModel, Field
from typing import Literal, List
import numpy as np
from audio.wavetables import wavetable_store
from constants import LfoWaveform

Waveform1D = Literal[tuple(wavetable_store.wavetable_1d_names)]
FilterType = Literal["Low Pass", "High Pass", "Band Pass"]

# Modulation sources and targets
ModulationSource = Literal["lfo1", "lfo2", "lfo3", "adsr1", "adsr2", "amp_adsr"]
ModulationTarget = Literal[
    "filter_cutoff", "filter_resonance", "filter2_cutoff", "filter2_resonance",
    "osc1_morph_x", "osc1_morph_y", "osc2_morph",
    "osc1_gain", "osc2_gain",
    "osc1_detune", "osc2_detune",
    "osc2_am", "osc2_fm",
    "lfo1_rate", "lfo2_rate", "lfo3_rate"
]

class ModulationRoute(BaseModel):
    source: ModulationSource
    target: ModulationTarget
    amount: float = Field(0.0, ge=-100.0, le=100.0)
    enabled: bool = False

class Oscillator1State(BaseModel):
    enabled: bool = True
    morph_x: float = Field(0.0, ge=0.0, le=1.0)
    morph_y: float = Field(0.0, ge=0.0, le=1.0)
    gain: float = Field(0.5, ge=0.0, le=1.0)
    detune_cents: float = Field(7.0, ge=-50.0, le=50.0)
    sub_osc_enabled: bool = False
    sub_osc_gain: float = Field(0.5, ge=0.0, le=1.0)

class Oscillator2State(BaseModel):
    enabled: bool = True
    wave_a: Waveform1D = "Sine"
    wave_b: Waveform1D = "Saw"
    morph: float = Field(0.0, ge=0.0, le=1.0)
    detune_cents: float = Field(7.0, ge=-50.0, le=50.0)
    gain: float = Field(0.5, ge=0.0, le=1.0)
    am_from_osc1: float = Field(0.0, ge=0.0, le=1.0)
    fm_from_osc1: float = Field(0.0, ge=0.0, le=1.0)

class ADSRState(BaseModel):
    attack_s: float = Field(0.02, ge=0.0, le=2.0)
    decay_s: float = Field(0.2, ge=0.0, le=2.0)
    sustain_level: float = Field(0.6, ge=0.0, le=1.0)
    release_s: float = Field(0.3, ge=0.0, le=5.0)
    curve: float = Field(0.5, ge=0.0, le=0.99)
    amount: float = Field(0.0, ge=-100.0, le=100.0)  # Modulation amount (separate from envelope)
    generation: int = 0

class MorphADSRState(BaseModel):
    enabled: bool = True
    attack_s: float = Field(0.1, ge=0.0, le=2.0)
    decay_s: float = Field(0.5, ge=0.0, le=2.0)
    sustain_level: float = Field(0.8, ge=0.0, le=1.0)
    release_s: float = Field(0.8, ge=0.0, le=5.0)
    curve: float = Field(0.5, ge=0.0, le=0.99)
    amount: float = Field(0.0, ge=-100.0, le=100.0)  # Modulation amount

class FilterState(BaseModel):
    enabled: bool = True
    filter_type: FilterType = "Low Pass"
    cutoff: float = Field(1000.0, ge=20.0, le=20000.0)
    resonance: float = Field(0.5, ge=0.1, le=10.0)
    generation: int = 0

class FilterRoutingState(BaseModel):
    routing_mode: Literal["series", "parallel"] = "series"
    filter1_enabled: bool = True
    filter2_enabled: bool = True

class LFOState(BaseModel):
    enabled: bool = True
    rate_hz: float = Field(1.0, ge=0.01, le=20.0)
    waveform: LfoWaveform = "sine"
    mod_amount: float = Field(0.0, ge=0.0, le=1.0)
    amount: float = Field(0.0, ge=-100.0, le=100.0)  # Modulation amount

class GlobalUnisonState(BaseModel):
    enabled: bool = False
    voices: int = Field(2, ge=2, le=16)
    detune_cents: float = Field(5.0, ge=-50.0, le=50.0)
    spread_cents: float = Field(10.0, ge=0.0, le=100.0)
    stereo_width: float = Field(0.5, ge=0.0, le=1.0)

class SynthState(BaseModel):
    osc1: Oscillator1State = Oscillator1State()
    osc2: Oscillator2State = Oscillator2State()
    adsr: ADSRState = ADSRState()
    lfo1: LFOState = LFOState()
    lfo2: LFOState = LFOState()
    lfo3: LFOState = LFOState()
    adsr1: MorphADSRState = MorphADSRState()
    adsr2: MorphADSRState = MorphADSRState()
    filter: FilterState = FilterState()
    filter2: FilterState = FilterState()
    filter_routing: FilterRoutingState = FilterRoutingState()
    global_unison: GlobalUnisonState = GlobalUnisonState()
    modulation_matrix: List[ModulationRoute] = []
    master_gain: float = Field(0.5, ge=0.0, le=1.0)
    sample_rate: int = 44100
    blocksize: int = 1024
    latency: str = 'low'

    def __init__(self, **data):
        super().__init__(**data)
        # Initialize default modulation routes if none exist
        if not self.modulation_matrix:
            self.modulation_matrix = [
                # Filter routes
                ModulationRoute(source="lfo1", target="filter_cutoff", amount=0.0, enabled=False),
                ModulationRoute(source="lfo2", target="filter_cutoff", amount=0.0, enabled=False),
                ModulationRoute(source="lfo3", target="filter_cutoff", amount=0.0, enabled=False),
                ModulationRoute(source="adsr1", target="filter_cutoff", amount=0.0, enabled=False),
                ModulationRoute(source="adsr2", target="filter_cutoff", amount=0.0, enabled=False),
                ModulationRoute(source="amp_adsr", target="filter_cutoff", amount=0.0, enabled=False),
                
                ModulationRoute(source="lfo1", target="filter_resonance", amount=0.0, enabled=False),
                ModulationRoute(source="lfo2", target="filter_resonance", amount=0.0, enabled=False),
                ModulationRoute(source="lfo3", target="filter_resonance", amount=0.0, enabled=False),
                ModulationRoute(source="adsr1", target="filter_resonance", amount=0.0, enabled=False),
                ModulationRoute(source="adsr2", target="filter_resonance", amount=0.0, enabled=False),
                ModulationRoute(source="amp_adsr", target="filter_resonance", amount=0.0, enabled=False),
                
                # Filter 2 routes
                ModulationRoute(source="lfo1", target="filter2_cutoff", amount=0.0, enabled=False),
                ModulationRoute(source="lfo2", target="filter2_cutoff", amount=0.0, enabled=False),
                ModulationRoute(source="lfo3", target="filter2_cutoff", amount=0.0, enabled=False),
                ModulationRoute(source="adsr1", target="filter2_cutoff", amount=0.0, enabled=False),
                ModulationRoute(source="adsr2", target="filter2_cutoff", amount=0.0, enabled=False),
                ModulationRoute(source="amp_adsr", target="filter2_cutoff", amount=0.0, enabled=False),
                
                ModulationRoute(source="lfo1", target="filter2_resonance", amount=0.0, enabled=False),
                ModulationRoute(source="lfo2", target="filter2_resonance", amount=0.0, enabled=False),
                ModulationRoute(source="lfo3", target="filter2_resonance", amount=0.0, enabled=False),
                ModulationRoute(source="adsr1", target="filter2_resonance", amount=0.0, enabled=False),
                ModulationRoute(source="adsr2", target="filter2_resonance", amount=0.0, enabled=False),
                ModulationRoute(source="amp_adsr", target="filter2_resonance", amount=0.0, enabled=False),
                
                # Oscillator morph routes
                ModulationRoute(source="lfo1", target="osc1_morph_x", amount=0.0, enabled=False),
                ModulationRoute(source="lfo2", target="osc1_morph_x", amount=0.0, enabled=False),
                ModulationRoute(source="lfo3", target="osc1_morph_x", amount=0.0, enabled=False),
                ModulationRoute(source="adsr1", target="osc1_morph_x", amount=0.0, enabled=False),
                ModulationRoute(source="adsr2", target="osc1_morph_x", amount=0.0, enabled=False),
                ModulationRoute(source="amp_adsr", target="osc1_morph_x", amount=0.0, enabled=False),
                
                ModulationRoute(source="lfo1", target="osc1_morph_y", amount=0.0, enabled=False),
                ModulationRoute(source="lfo2", target="osc1_morph_y", amount=0.0, enabled=False),
                ModulationRoute(source="lfo3", target="osc1_morph_y", amount=0.0, enabled=False),
                ModulationRoute(source="adsr1", target="osc1_morph_y", amount=0.0, enabled=False),
                ModulationRoute(source="adsr2", target="osc1_morph_y", amount=0.0, enabled=False),
                ModulationRoute(source="amp_adsr", target="osc1_morph_y", amount=0.0, enabled=False),
                
                ModulationRoute(source="lfo1", target="osc2_morph", amount=0.0, enabled=False),
                ModulationRoute(source="lfo2", target="osc2_morph", amount=0.0, enabled=False),
                ModulationRoute(source="lfo3", target="osc2_morph", amount=0.0, enabled=False),
                ModulationRoute(source="adsr1", target="osc2_morph", amount=0.0, enabled=False),
                ModulationRoute(source="adsr2", target="osc2_morph", amount=0.0, enabled=False),
                ModulationRoute(source="amp_adsr", target="osc2_morph", amount=0.0, enabled=False),
                # LFO rate modulation
                ModulationRoute(source="lfo1", target="lfo1_rate", amount=0.0, enabled=False),
                ModulationRoute(source="lfo2", target="lfo1_rate", amount=0.0, enabled=False),
                ModulationRoute(source="lfo3", target="lfo1_rate", amount=0.0, enabled=False),
                ModulationRoute(source="adsr1", target="lfo1_rate", amount=0.0, enabled=False),
                ModulationRoute(source="adsr2", target="lfo1_rate", amount=0.0, enabled=False),
                ModulationRoute(source="amp_adsr", target="lfo1_rate", amount=0.0, enabled=False),

                ModulationRoute(source="lfo1", target="lfo2_rate", amount=0.0, enabled=False),
                ModulationRoute(source="lfo2", target="lfo2_rate", amount=0.0, enabled=False),
                ModulationRoute(source="lfo3", target="lfo2_rate", amount=0.0, enabled=False),
                ModulationRoute(source="adsr1", target="lfo2_rate", amount=0.0, enabled=False),
                ModulationRoute(source="adsr2", target="lfo2_rate", amount=0.0, enabled=False),
                ModulationRoute(source="amp_adsr", target="lfo2_rate", amount=0.0, enabled=False),

                ModulationRoute(source="lfo1", target="lfo3_rate", amount=0.0, enabled=False),
                ModulationRoute(source="lfo2", target="lfo3_rate", amount=0.0, enabled=False),
                ModulationRoute(source="lfo3", target="lfo3_rate", amount=0.0, enabled=False),
                ModulationRoute(source="adsr1", target="lfo3_rate", amount=0.0, enabled=False),
                ModulationRoute(source="adsr2", target="lfo3_rate", amount=0.0, enabled=False),
                ModulationRoute(source="amp_adsr", target="lfo3_rate", amount=0.0, enabled=False),

                # Oscillator gains
                ModulationRoute(source="lfo1", target="osc1_gain", amount=0.0, enabled=False),
                ModulationRoute(source="lfo2", target="osc1_gain", amount=0.0, enabled=False),
                ModulationRoute(source="lfo3", target="osc1_gain", amount=0.0, enabled=False),
                ModulationRoute(source="adsr1", target="osc1_gain", amount=0.0, enabled=False),
                ModulationRoute(source="adsr2", target="osc1_gain", amount=0.0, enabled=False),
                ModulationRoute(source="amp_adsr", target="osc1_gain", amount=0.0, enabled=False),

                ModulationRoute(source="lfo1", target="osc2_gain", amount=0.0, enabled=False),
                ModulationRoute(source="lfo2", target="osc2_gain", amount=0.0, enabled=False),
                ModulationRoute(source="lfo3", target="osc2_gain", amount=0.0, enabled=False),
                ModulationRoute(source="adsr1", target="osc2_gain", amount=0.0, enabled=False),
                ModulationRoute(source="adsr2", target="osc2_gain", amount=0.0, enabled=False),
                ModulationRoute(source="amp_adsr", target="osc2_gain", amount=0.0, enabled=False),

                # Oscillator detune (in cents)
                ModulationRoute(source="lfo1", target="osc1_detune", amount=0.0, enabled=False),
                ModulationRoute(source="lfo2", target="osc1_detune", amount=0.0, enabled=False),
                ModulationRoute(source="lfo3", target="osc1_detune", amount=0.0, enabled=False),
                ModulationRoute(source="adsr1", target="osc1_detune", amount=0.0, enabled=False),
                ModulationRoute(source="adsr2", target="osc1_detune", amount=0.0, enabled=False),
                ModulationRoute(source="amp_adsr", target="osc1_detune", amount=0.0, enabled=False),

                ModulationRoute(source="lfo1", target="osc2_detune", amount=0.0, enabled=False),
                ModulationRoute(source="lfo2", target="osc2_detune", amount=0.0, enabled=False),
                ModulationRoute(source="lfo3", target="osc2_detune", amount=0.0, enabled=False),
                ModulationRoute(source="adsr1", target="osc2_detune", amount=0.0, enabled=False),
                ModulationRoute(source="adsr2", target="osc2_detune", amount=0.0, enabled=False),
                ModulationRoute(source="amp_adsr", target="osc2_detune", amount=0.0, enabled=False),

                # Osc2 AM and FM from osc1
                ModulationRoute(source="lfo1", target="osc2_am", amount=0.0, enabled=False),
                ModulationRoute(source="lfo2", target="osc2_am", amount=0.0, enabled=False),
                ModulationRoute(source="lfo3", target="osc2_am", amount=0.0, enabled=False),
                ModulationRoute(source="adsr1", target="osc2_am", amount=0.0, enabled=False),
                ModulationRoute(source="adsr2", target="osc2_am", amount=0.0, enabled=False),
                ModulationRoute(source="amp_adsr", target="osc2_am", amount=0.0, enabled=False),

                ModulationRoute(source="lfo1", target="osc2_fm", amount=0.0, enabled=False),
                ModulationRoute(source="lfo2", target="osc2_fm", amount=0.0, enabled=False),
                ModulationRoute(source="lfo3", target="osc2_fm", amount=0.0, enabled=False),
                ModulationRoute(source="adsr1", target="osc2_fm", amount=0.0, enabled=False),
                ModulationRoute(source="adsr2", target="osc2_fm", amount=0.0, enabled=False),
                ModulationRoute(source="amp_adsr", target="osc2_fm", amount=0.0, enabled=False),
            ]

    def update_osc_param(self, osc_num: int, param: str, value: any):
        if osc_num == 1:
            self.osc1 = self.osc1.copy(update={param: value})
        else:
            self.osc2 = self.osc2.copy(update={param: value})

    def update_adsr(self, param: str, value: float):
        self.adsr = self.adsr.copy(update={param: value, 'generation': self.adsr.generation + 1})
    
    def update_lfo1(self, param: str, value: any):
        self.lfo1 = self.lfo1.copy(update={param: value})

    def update_lfo2(self, param: str, value: any):
        self.lfo2 = self.lfo2.copy(update={param: value})

    def update_lfo3(self, param: str, value: any):
        self.lfo3 = self.lfo3.copy(update={param: value})

    def update_adsr1(self, param: str, value: any):
        self.adsr1 = self.adsr1.copy(update={param: value})

    def update_adsr2(self, param: str, value: any):
        self.adsr2 = self.adsr2.copy(update={param: value})

    def update_filter(self, param: str, value: any):
        self.filter = self.filter.copy(update={param: value, 'generation': self.filter.generation + 1})

    def update_filter2(self, param: str, value: any):
        self.filter2 = self.filter2.copy(update={param: value, 'generation': self.filter2.generation + 1})

    def update_filter_routing(self, param: str, value: any):
        self.filter_routing = self.filter_routing.copy(update={param: value})

    def update_global_unison(self, param: str, value: any):
        self.global_unison = self.global_unison.copy(update={param: value})

    def update_modulation_route(self, route_index: int, param: str, value: any):
        if 0 <= route_index < len(self.modulation_matrix):
            route = self.modulation_matrix[route_index]
            updated_route = route.copy(update={param: value})
            self.modulation_matrix[route_index] = updated_route

    def add_modulation_route(self, source: ModulationSource, target: ModulationTarget, amount: float = 0.0):
        route = ModulationRoute(source=source, target=target, amount=amount, enabled=True)
        self.modulation_matrix.append(route)

    def remove_modulation_route(self, route_index: int):
        if 0 <= route_index < len(self.modulation_matrix):
            self.modulation_matrix.pop(route_index)