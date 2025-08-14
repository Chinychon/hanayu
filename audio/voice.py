import numpy as np
from .oscillator import Oscillator
from .envelope import ADSREnvelope

def cents_to_ratio(cents):
    """Converts cents to a frequency ratio."""
    return 2**(cents / 1200)

class Voice:
    def __init__(self, base_frequency, velocity, state, sample_rate):
        self.base_frequency = base_frequency
        self.velocity_scale = velocity / 127.0
        self.envelope = ADSREnvelope(sample_rate, **state.adsr.model_dump())
        self.is_active = True

        self.osc1_voices = self._create_unison_bank(state.osc1, base_frequency, sample_rate)
        self.osc2_voices = self._create_unison_bank(state.osc2, base_frequency, sample_rate)
        
        self.envelope.note_on()

    def _create_unison_bank(self, settings, base_freq, sample_rate):
        voices = []
        if not settings.enabled:
            return voices
        
        voices.append(self._create_oscillator(settings, base_freq, 0.5, sample_rate))
        for i in range(settings.unison_voices):
            detune_amount = (i + 1) * settings.unison_spread_cents
            pan = 0.5 + ((-1)**i) * (i + 1) / (settings.unison_voices + 1) * 0.5
            voices.append(self._create_oscillator(settings, base_freq, pan, sample_rate, detune_amount))
            voices.append(self._create_oscillator(settings, base_freq, 1.0 - pan, sample_rate, -detune_amount))
        return voices

    def _create_oscillator(self, settings, base_freq, pan, sample_rate, detune_cents=0):
        osc = Oscillator(sample_rate, settings.waveform)
        detune_ratio = cents_to_ratio(settings.detune_cents + detune_cents)
        osc.set_frequency(base_freq * detune_ratio)
        osc.set_pan(pan)
        return osc

    def note_off(self):
        self.envelope.note_off()

    def generate_samples(self, frames):
        if not self.envelope.is_active:
            self.is_active = False
            return np.zeros((frames, 2)), np.zeros((frames, 2))

        osc1_output = np.zeros((frames, 2))
        if self.osc1_voices:
            osc1_output = np.sum([osc.generate_samples(frames) for osc in self.osc1_voices], axis=0)

        osc2_output = np.zeros((frames, 2))
        if self.osc2_voices:
            osc2_output = np.sum([osc.generate_samples(frames) for osc in self.osc2_voices], axis=0)
        
        env = self.envelope.process(frames)
        
        return osc1_output * env * self.velocity_scale, osc2_output * env * self.velocity_scale
