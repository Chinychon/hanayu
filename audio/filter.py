import numpy as np
from enum import Enum
import numba

class FilterType(Enum):
    LOW_PASS = "Low Pass"
    HIGH_PASS = "High Pass"
    BAND_PASS = "Band Pass"

@numba.njit
def svf_process(buffer, z1, z2, g, k, filter_type_int):
    frames, channels = buffer.shape
    out = np.zeros_like(buffer)
    for c in range(channels):
        x = buffer[:, c]
        z1c, z2c = z1[c], z2[c]
        for n in range(frames):
            hp = x[n] - z2c - k * z1c
            bp = np.tanh(g * hp + z1c)  # tanh prevents runaway
            lp = np.tanh(g * bp + z2c)
            z1c, z2c = bp, lp

            if filter_type_int == 0:  # 0=LP,1=HP,2=BP
                out[n, c] = lp
            elif filter_type_int == 1:
                out[n, c] = hp
            else:
                out[n, c] = bp
        z1[c], z2[c] = z1c, z2c
    return out, z1, z2

class Filter:
    """
    Stable stereo state-variable filter (Chamberlin SVF) without drive.
    Safe near Nyquist, CPU-friendly.
    """
    def __init__(self, sample_rate):
        self.sample_rate = sample_rate
        self.cutoff = 1000.0
        self.resonance = 0.5
        self.filter_type = "Low Pass"
        self.smoothing_alpha = 0.1

        # Integrator states (stereo)
        self.z1 = np.zeros(2, dtype=np.float32)
        self.z2 = np.zeros(2, dtype=np.float32)

        # Smoothed coefficients
        self.g = 0.0
        self.k = 0.0
        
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

        # Clip cutoff to stay safely below Nyquist
        safe_cutoff = np.clip(cutoff, 20.0, self.sample_rate * 0.45)
        self.cutoff = safe_cutoff
        self.resonance = np.clip(resonance, 0.1, 5.0)  # keep resonance reasonable
        self.filter_type = filter_type
        self._update_coeffs()
        
        self._last_cutoff = cutoff
        self._last_resonance = resonance
        self._last_filter_type = filter_type

    def _update_coeffs(self):
        # Use sin-based coefficient for stability
        f = 2.0 * np.sin(np.pi * self.cutoff / self.sample_rate)
        self.target_g = min(f, 1.0)        # prevent extreme gain
        self.target_k = min(1.0 / self.resonance, 10.0)

    def process(self, input_buffer: np.ndarray) -> np.ndarray:
        # Smooth coefficients
        self.g += self.smoothing_alpha * (self.target_g - self.g)
        self.k += self.smoothing_alpha * (self.target_k - self.k)
        
        filter_type_map = {"Low Pass": 0, "High Pass": 1, "Band Pass": 2}
        filter_type_int = filter_type_map[self.filter_type]

        out, self.z1, self.z2 = svf_process(input_buffer, self.z1, self.z2, self.g, self.k, filter_type_int)
        return out