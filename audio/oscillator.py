import numpy as np
from constants import OSCILLATOR_WAVEFORMS as WAVEFORMS
from constants import MAX_UNISON_VOICES
from .utils import oscillator_process_jit

class Oscillator:
    def __init__(self, sample_rate, table_size=1024):
        self.sample_rate = sample_rate
        self.table_size = table_size
        self.wavetable = self._create_wavetable()
        
        # Initialize with fixed-size padded arrays
        self.phases = np.zeros(MAX_UNISON_VOICES, dtype=np.float32)
        self.frequencies = np.zeros(MAX_UNISON_VOICES, dtype=np.float32)
        self.pans = np.zeros(MAX_UNISON_VOICES, dtype=np.float32)
        self.num_unison_voices = 1

    def _create_wavetable(self):
        t = np.linspace(0, 1, self.table_size, endpoint=False, dtype=np.float32)
        wavetable = np.zeros((len(WAVEFORMS), self.table_size), dtype=np.float32)
        wavetable[WAVEFORMS.index("sine")] = np.sin(2 * np.pi * t)
        wavetable[WAVEFORMS.index("square")] = np.sign(np.sin(2 * np.pi * t))
        wavetable[WAVEFORMS.index("triangle")] = 2 * np.abs(2 * (t - np.floor(t + 0.5))) - 1
        wavetable[WAVEFORMS.index("sawtooth")] = 2 * (t - np.floor(t + 0.5))
        return wavetable

    def set_unison_params(self, frequencies, pans):
        num_voices = len(frequencies)
        self.num_unison_voices = num_voices

        # Clear old values
        self.frequencies.fill(0.0)
        self.pans.fill(0.0)
        self.phases.fill(0.0)

        # Set new values
        self.frequencies[:num_voices] = frequencies.astype(np.float32)
        self.pans[:num_voices] = pans.astype(np.float32)
        
        # Initialize phases randomly
        self.phases[:num_voices] = np.random.rand(num_voices).astype(np.float32) * self.table_size

    def generate_unison_samples_into(self, output_buffer, frames, waveform_index, gain=1.0, add=False):
        # This method will no longer be used by the polyphonic engine,
        # but we keep it for potential single-voice processing or testing.
        self.phases = oscillator_process_jit(
            output_buffer, frames, self.wavetable, waveform_index,
            self.phases, self.frequencies, self.table_size, self.sample_rate,
            self.pans, gain, add, self.num_unison_voices
        )
