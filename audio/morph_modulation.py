class MorphModulation:
    """Handles modulation for morph parameters (0.0 to 1.0 range)"""
    
    @staticmethod
    def apply_morph_modulation(base_value, modulation_signal, modulation_amount):
        """Apply modulation to morph parameters (0.0 to 1.0 range)"""
        # Morph parameters range from 0.0 to 1.0
        # At 100% modulation, should cover full range
        full_range = 1.0
        modulated_value = base_value + (modulation_signal * modulation_amount * full_range)
        return max(0.0, min(1.0, modulated_value))  # Clamp to valid range
