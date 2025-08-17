# audio/oscillator.py
import numpy as np
from constants import MAX_UNISON_VOICES
from .wavetables import wavetable_store
from .utils import oscillator_process_2d_jit, oscillator_process_1d_jit

class Oscillator1:
    """
    2D Wavetable Oscillator with XY morphing.
    """
    def __init__(self, sample_rate):
        self.sample_rate = sample_rate
        self.wavetable = wavetable_store.wavetable_2d
        self.table_size = self.wavetable.shape[2]
        
        self.phases = np.zeros(MAX_UNISON_VOICES, dtype=np.float32)
        self.frequencies = np.zeros(MAX_UNISON_VOICES, dtype=np.float32)
        self.pans = np.zeros(MAX_UNISON_VOICES, dtype=np.float32)
        self.num_unison_voices = 1

    def set_unison_params(self, frequencies, pans):
        num_voices = len(frequencies)
        self.num_unison_voices = num_voices
        self.frequencies[:num_voices] = frequencies.astype(np.float32)
        self.pans[:num_voices] = pans.astype(np.float32)
        self.phases[:num_voices] = np.random.rand(num_voices).astype(np.float32) * self.table_size

    def process_into(self, output_buffer, frames, morph_x, morph_y, gain=1.0, add=False):
        self.phases = oscillator_process_2d_jit(
            output_buffer, frames, self.wavetable,
            self.phases, self.frequencies, self.table_size, self.sample_rate,
            self.pans, gain, add, self.num_unison_voices,
            morph_x, morph_y
        )

class Oscillator2:
    """
    1D Wavetable Oscillator with morphing between two waveforms.
    """
    def __init__(self, sample_rate):
        self.sample_rate = sample_rate
        self.wavetable = wavetable_store.wavetable_1d_array
        self.table_size = self.wavetable.shape[1]

        self.phases = np.zeros(MAX_UNISON_VOICES, dtype=np.float32)
        self.frequencies = np.zeros(MAX_UNISON_VOICES, dtype=np.float32)
        self.pans = np.zeros(MAX_UNISON_VOICES, dtype=np.float32)
        self.num_unison_voices = 1

    def set_unison_params(self, frequencies, pans):
        num_voices = len(frequencies)
        self.num_unison_voices = num_voices
        self.frequencies[:num_voices] = frequencies.astype(np.float32)
        self.pans[:num_voices] = pans.astype(np.float32)
        self.phases[:num_voices] = np.random.rand(num_voices).astype(np.float32) * self.table_size

    def process_into(self, output_buffer, frames, wave_a_idx, wave_b_idx, morph, gain=1.0, add=False):
        self.phases = oscillator_process_1d_jit(
            output_buffer, frames, self.wavetable,
            self.phases, self.frequencies, self.table_size, self.sample_rate,
            self.pans, gain, add, self.num_unison_voices,
            wave_a_idx, wave_b_idx, morph
        )