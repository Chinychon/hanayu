import numpy as np
from constants import OSCILLATOR_WAVEFORMS as WAVEFORMS
from .utils import oscillator_process_jit

class Oscillator:
    def __init__(self, sample_rate, table_size=1024):
        self.sample_rate = sample_rate
        self.table_size = table_size
        self.wavetable = self._create_wavetable()
        self.phases = np.array([0.0], dtype=np.float32)
        self.frequencies = np.array([0.0], dtype=np.float32)
        self.pans = np.array([0.5], dtype=np.float32)

    def _create_wavetable(self):
        t = np.linspace(0, 1, self.table_size, endpoint=False, dtype=np.float32)
        wavetable = np.zeros((len(WAVEFORMS), self.table_size), dtype=np.float32)
        wavetable[WAVEFORMS.index("sine")] = np.sin(2 * np.pi * t)
        wavetable[WAVEFORMS.index("square")] = np.sign(np.sin(2 * np.pi * t))
        wavetable[WAVEFORMS.index("triangle")] = 2 * np.abs(2 * (t - np.floor(t + 0.5))) - 1
        wavetable[WAVEFORMS.index("sawtooth")] = 2 * (t - np.floor(t + 0.5))
        return wavetable

    def set_unison_params(self, frequencies, pans, phases=None):
        self.frequencies = frequencies.astype(np.float32)
        self.pans = pans.astype(np.float32)
        if phases is not None:
            self.phases = phases.astype(np.float32)
        else:
            self.phases = np.random.rand(len(frequencies)).astype(np.float32) * self.table_size

    def generate_unison_samples_into(self, output_buffer, frames, waveform_index, gain=1.0, add=False):
        import numpy as np
from constants import OSCILLATOR_WAVEFORMS as WAVEFORMS
from .utils import oscillator_process_jit

class Oscillator:
    def __init__(self, sample_rate, table_size=1024):
        self.sample_rate = sample_rate
        self.table_size = table_size
        self.wavetable = self._create_wavetable()
        self.phases = np.array([0.0], dtype=np.float32)
        self.frequencies = np.array([0.0], dtype=np.float32)
        self.pans = np.array([0.5], dtype=np.float32)

    def _create_wavetable(self):
        t = np.linspace(0, 1, self.table_size, endpoint=False, dtype=np.float32)
        wavetable = np.zeros((len(WAVEFORMS), self.table_size), dtype=np.float32)
        wavetable[WAVEFORMS.index("sine")] = np.sin(2 * np.pi * t)
        wavetable[WAVEFORMS.index("square")] = np.sign(np.sin(2 * np.pi * t))
        wavetable[WAVEFORMS.index("triangle")] = 2 * np.abs(2 * (t - np.floor(t + 0.5))) - 1
        wavetable[WAVEFORMS.index("sawtooth")] = 2 * (t - np.floor(t + 0.5))
        return wavetable

    def set_unison_params(self, frequencies, pans, phases=None):
        self.frequencies = frequencies.astype(np.float32)
        self.pans = pans.astype(np.float32)
        if phases is not None:
            self.phases = phases.astype(np.float32)
        else:
            self.phases = np.random.rand(len(frequencies)).astype(np.float32) * self.table_size

    def generate_unison_samples_into(self, output_buffer, frames, waveform_index, gain=1.0, add=False):
        self.phases = oscillator_process_jit(
            output_buffer, frames, self.wavetable, waveform_index,
            self.phases, self.frequencies, self.table_size, self.sample_rate,
            self.pans, gain, add
        )
