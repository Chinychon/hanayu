import numpy as np

class Oscillator:
    def __init__(self, sample_rate, waveform='sine', table_size=4096):
        self.sample_rate = sample_rate
        self.table_size = table_size
        self.wavetable = self._create_wavetable(waveform)
        self.phase = np.random.rand() * self.table_size
        self.frequency = 0.0
        self.pan = 0.5

    def set_frequency(self, freq):
        self.frequency = freq

    def set_pan(self, pan):
        self.pan = pan

    def _create_wavetable(self, waveform):
        if waveform == 'sine': return self._create_sine_wavetable()
        if waveform == 'square': return self._create_bandlimited_square_wavetable()
        if waveform == 'sawtooth': return self._create_bandlimited_sawtooth_wavetable()
        if waveform == 'triangle': return self._create_bandlimited_triangle_wavetable()
        return self._create_sine_wavetable()

    def _create_sine_wavetable(self):
        return np.sin(2 * np.pi * np.arange(self.table_size) / self.table_size).astype(np.float32)

    def _create_bandlimited_square_wavetable(self, num_harmonics=50):
        t = np.linspace(0, 1, self.table_size, endpoint=False); w = 2 * np.pi * t
        samples = np.zeros(self.table_size)
        for k in range(1, num_harmonics + 1):
            harmonic = 2 * k - 1; samples += (4 / np.pi) * (np.sin(harmonic * w) / harmonic)
        if np.max(np.abs(samples)) > 0: samples /= np.max(np.abs(samples))
        return samples.astype(np.float32)

    def _create_bandlimited_sawtooth_wavetable(self, num_harmonics=50):
        t = np.linspace(0, 1, self.table_size, endpoint=False); w = 2 * np.pi * t
        samples = np.zeros(self.table_size)
        for k in range(1, num_harmonics + 1):
            samples += (2 / np.pi) * (((-1)**(k+1)) * np.sin(k * w) / k)
        if np.max(np.abs(samples)) > 0: samples /= np.max(np.abs(samples))
        return samples.astype(np.float32)

    def _create_bandlimited_triangle_wavetable(self, num_harmonics=50):
        t = np.linspace(0, 1, self.table_size, endpoint=False); w = 2 * np.pi * t
        samples = np.zeros(self.table_size)
        for k in range(num_harmonics):
            harmonic = 2 * k + 1; samples += (8 / np.pi**2) * (((-1)**k) * np.sin(harmonic * w) / (harmonic**2))
        if np.max(np.abs(samples)) > 0: samples /= np.max(np.abs(samples))
        return samples.astype(np.float32)

    def generate_samples(self, frames):
        increment = self.table_size * self.frequency / self.sample_rate
        indices = (self.phase + np.arange(frames) * increment) % self.table_size
        self.phase = (self.phase + frames * increment) % self.table_size
        mono_samples = self.wavetable[indices.astype(int)].reshape(-1, 1)
        left_gain = np.cos(self.pan * np.pi / 2)
        right_gain = np.sin(self.pan * np.pi / 2)
        return np.hstack((mono_samples * left_gain, mono_samples * right_gain))
