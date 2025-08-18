# constants.py
import numpy as np
from typing import Literal

# Audio constants
SAMPLE_RATE = 44100
BLOCKSIZE = 256
LATENCY = 0.005
TABLE_SIZE = 2048  # Wavetable size for all oscillators

# LFO waveform types
LfoWaveform = Literal["sine", "sawtooth", "square", "triangle"]

# LFO waveform mapping
LFO_WAVEFORM_MAP = {wave: i for i, wave in enumerate(LfoWaveform.__args__)}

# Oscillator constants
OSCILLATOR_WAVEFORMS = ["sine", "sawtooth", "square", "triangle"]
FILTER_TYPES = ["Low Pass", "High Pass", "Band Pass"]

# Voice constants
MAX_UNISON_VOICES = 17  # Max unison voices for an oscillator (1 base voice + 16 side voices)
MAX_VOICES = 32         # Max polyphony
MAX_EVENTS_PER_BLOCK = 32

# Audio processing constants
GAIN_COMPENSATION_SMOOTHING = 0.1  # Smoothing factor for gain compensation
MIN_ATTACK_SAMPLES = 3             # Minimum attack samples for stability
MIN_DECAY_RELEASE_SAMPLES = 1      # Minimum decay/release samples for stability
