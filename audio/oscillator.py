import numpy as np
from constants import OSCILLATOR_WAVEFORMS as WAVEFORMS

class Oscillator:
    def __init__(self, sample_rate, table_size=1024):
        self.sample_rate = sample_rate
        self.table_size = table_size
        self.wavetable = self._create_wavetable()
        self.phases = np.random.rand(1) * self.table_size
        self.frequencies = np.array([0.0])
        self.pans = np.array([0.5])

    def _create_wavetable(self):
        t = np.linspace(0, 1, self.table_size, endpoint=False)
        wavetable = np.zeros((len(WAVEFORMS), self.table_size), dtype=np.float32)
        
        wavetable[WAVEFORMS.index("sine")] = np.sin(2 * np.pi * t)
        wavetable[WAVEFORMS.index("square")] = np.sign(np.sin(2 * np.pi * t))
        wavetable[WAVEFORMS.index("triangle")] = 2 * np.abs(2 * (t - np.floor(t + 0.5))) - 1
        wavetable[WAVEFORMS.index("sawtooth")] = 2 * (t - np.floor(t + 0.5))
        
        return wavetable

    def set_unison_params(self, frequencies, pans, phases=None):
        self.frequencies = frequencies
        self.pans = pans
        if phases is not None:
            self.phases = phases
        else:
            self.phases = np.random.rand(len(frequencies)) * self.table_size

    def generate_unison_samples_into(self, output_buffer, frames, waveform_index, gain=1.0, add=False):
        waveform = self.wavetable[waveform_index]

        increments = self.table_size * self.frequencies / self.sample_rate
        
        ramp = np.arange(frames)
        phase_matrix = ramp[:, np.newaxis] * increments[np.newaxis, :]
        
        indices = self.phases[np.newaxis, :] + phase_matrix
        indices %= self.table_size
        
        idx_floor = indices.astype(int)
        idx_frac = indices - idx_floor
        idx_ceil = (idx_floor + 1) % self.table_size

        sample1 = waveform[idx_floor]
        sample2 = waveform[idx_ceil]
        mono_samples = sample1 + (sample2 - sample1) * idx_frac

        left_gains = np.cos(self.pans * np.pi / 2)[np.newaxis, :]
        right_gains = np.sin(self.pans * np.pi / 2)[np.newaxis, :]

        stereo_samples = mono_samples[:, :, np.newaxis] * np.stack([left_gains, right_gains], axis=-1)
        
        mixed_stereo = np.sum(stereo_samples, axis=1) * gain

        if add:
            output_buffer += mixed_stereo
        else:
            output_buffer[:] = mixed_stereo

        self.phases = (self.phases + increments * frames) % self.table_size
