import numpy as np

class Filter:
    def __init__(self, sample_rate):
        self.sample_rate = sample_rate
        self.cutoff = 1000.0
        self.resonance = 0.5
        self.filter_type = "Low Pass"

        self.g = 0.0
        self.R = 0.0
        
        self._update_coeffs()

    def set_params(self, cutoff, resonance, filter_type):
        self.cutoff = cutoff
        self.resonance = resonance
        self.filter_type = filter_type
        self._update_coeffs()

    def _update_coeffs(self):
        """Calculate filter coefficients g and R from cutoff and resonance"""
        self.g = np.tan(np.pi * self.cutoff / self.sample_rate)
        self.R = 1.0 / max(0.001, self.resonance)

    def apply_cutoff_modulation(self, base_g, modulation_signal, modulation_amount):
        """Apply modulation to filter cutoff (20Hz to 20kHz range)"""
        # Convert g back to cutoff for modulation, then back to g
        current_cutoff = np.arctan(base_g) * self.sample_rate / np.pi
        
        # Filter cutoff ranges from 20Hz to 20kHz
        # At 100% modulation, should cover full range
        full_range = 20000.0 - 20.0  # 19980 Hz range
        new_cutoff = current_cutoff + (modulation_signal * modulation_amount * full_range)
        new_cutoff = max(20.0, min(20000.0, new_cutoff))  # Clamp to valid range
        
        return np.tan(np.pi * new_cutoff / self.sample_rate)
    
    def apply_resonance_modulation(self, base_R, modulation_signal, modulation_amount):
        """Apply modulation to filter resonance (0.1 to 10.0 range)"""
        # Convert R to resonance for modulation, then back to R
        current_resonance = 1.0 / max(0.001, base_R)
        
        # Filter resonance ranges from 0.1 to 10.0
        # At 100% modulation, should cover full range
        full_range = 10.0 - 0.1  # 9.9 range
        new_resonance = current_resonance + (modulation_signal * modulation_amount * full_range)
        new_resonance = max(0.1, min(10.0, new_resonance))  # Clamp to valid range
        
        return 1.0 / max(0.001, new_resonance)
