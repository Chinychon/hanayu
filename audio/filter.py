import numpy as np

class Filter:
    def __init__(self, sample_rate):
        self.sample_rate = sample_rate
        self.cutoff = 1000.0
        self.resonance = 0.5
        self.filter_type = "Low Pass"

        self.g = 0.0
        self.R = 0.0

    def set_params(self, cutoff, resonance, filter_type):
        self.cutoff = cutoff
        self.resonance = resonance
        self.filter_type = filter_type
        self._update_coeffs()

    def _update_coeffs(self):
        self.g = np.tan(np.pi * self.cutoff / self.sample_rate)
        self.R = 1.0 / max(0.001, self.resonance)