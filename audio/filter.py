import numpy as np
from enum import Enum

class FilterType(Enum):
    LOW_PASS = "Low Pass"
    HIGH_PASS = "High Pass"
    BAND_PASS = "Band Pass"

class Filter:
    """
    Fully stable stereo state-variable filter.
    Safe even at Nyquist. No drive. CPU-friendly.
    """
    def __init__(self, sample_rate):
        self.fs = sample_rate
        self.cutoff = 1000.0
        self.resonance = 0.5
        self.filter_type = FilterType.LOW_PASS

        # Integrator states
        self.z1 = np.zeros(2, dtype=np.float32)
        self.z2 = np.zeros(2, dtype=np.float32)

        # Coefficients
        self.g = 0.0
        self.k = 0.0
        self.smoothing = 0.05
        
        # Cached parameters
        self._last_cutoff = 0.0
        self._last_resonance = 0.0
        self._last_filter_type = None

        self._update_coeffs()

    def set_params(self, cutoff, resonance, filter_type):
        if (cutoff == self._last_cutoff and 
            resonance == self._last_resonance and 
            filter_type == self._last_filter_type):
            return

        # Clip cutoff safely below Nyquist
        self.cutoff = np.clip(cutoff, 20.0, self.fs * 0.49)
        # Moderate resonance
        self.resonance = np.clip(resonance, 0.1, 2.0)
        self.filter_type = filter_type
        self._update_coeffs()
        
        self._last_cutoff = cutoff
        self._last_resonance = resonance
        self._last_filter_type = filter_type

    def _update_coeffs(self):
        # Use tanh-limited g to prevent runaway at high cutoff
        f = np.tan(np.pi * self.cutoff / self.fs)
        self.target_g = min(f, 0.99)
        self.target_k = 1.0 / self.resonance

    def process(self, buffer: np.ndarray) -> np.ndarray:
        frames, channels = buffer.shape
        out = np.zeros_like(buffer, dtype=np.float32)

        # Smooth coefficients
        self.g += self.smoothing * (self.target_g - self.g)
        self.k += self.smoothing * (self.target_k - self.k)
        g, k = self.g, self.k

        for c in range(channels):
            x = buffer[:, c]
            z1, z2 = self.z1[c], self.z2[c]
            
            out_chan = np.empty(frames, dtype=np.float32)

            for n in range(frames):
                hp = x[n] - z2 - k * z1
                bp = np.tanh(g * hp + z1)
                lp = np.tanh(g * bp + z2)
                z1, z2 = bp, lp

                if self.filter_type == FilterType.LOW_PASS:
                    out_chan[n] = lp
                elif self.filter_type == FilterType.HIGH_PASS:
                    out_chan[n] = hp
                else:
                    out_chan[n] = bp
            
            out[:, c] = out_chan
            self.z1[c], self.z2[c] = z1, z2

        return out
