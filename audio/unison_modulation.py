class UnisonModulation:
    """Handles modulation for unison parameters (-100 to +100 range)"""
    
    @staticmethod
    def apply_unison_modulation(base_value, modulation_signal, modulation_amount):
        """Apply modulation to unison parameters (-100 to +100 range)"""
        # Unison parameters range from -100 to +100
        # At 100% modulation, should cover full range
        full_range = 200.0  # Total range from -100 to +100
        modulated_value = base_value + (modulation_signal * modulation_amount * full_range)
        return max(-100.0, min(100.0, modulated_value))  # Clamp to valid range
