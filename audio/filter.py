import numpy as np

class Filter:
    def __init__(self, sample_rate):
        self.sample_rate = sample_rate
        self.cutoff = 1000.0
        self.resonance = 0.5
        self.filter_type = "Low Pass"

        # Adaptive smoothing: faster for big changes, slower for small changes
        self.smoothing_alpha = 0.2

        # Integrator states (stereo) - these will be managed per-voice in the engine
        self.z1 = np.zeros(2, dtype=np.float32)
        self.z2 = np.zeros(2, dtype=np.float32)

        # Smoothed coefficients - also managed per-voice
        self.g = 0.0
        self.k = 0.0
        
        # Target coefficients
        self.target_g = 0.0
        self.target_k = 0.0

    def set_params(self, cutoff, resonance, filter_type):
        self.cutoff = cutoff
        self.resonance = resonance
        self.filter_type = filter_type
        self._update_coeffs()

    def _update_coeffs(self):
        # Use sin-based coefficient for stability
        f = 2.0 * np.sin(np.pi * self.cutoff / self.sample_rate)
        self.target_g = min(f, 1.0)
        self.target_k = min(1.0 / self.resonance, 10.0)

        # Add a gentle nonlinearity to g for warmth
        self.target_g *= 0.8 + 0.2 * np.tanh(self.target_g)