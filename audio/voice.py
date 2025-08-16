import numpy as np
from .oscillator import Oscillator
from constants import OSCILLATOR_WAVEFORMS as WAVEFORMS
from .envelope import ADSREnvelope
from .filter import Filter, FilterType as FT
import time

def cents_to_ratio(cents):
    """Converts cents to a frequency ratio."""
    return 2**(cents / 1200)

class Voice:
    def __init__(self, base_frequency, velocity, synth_state, sample_rate):
        self.note = None
        self.base_frequency = base_frequency
        self.velocity_scale = velocity / 127.0
        self.synth_state = synth_state
        self.sample_rate = sample_rate
        
        self.osc1 = Oscillator(sample_rate)
        self.osc2 = Oscillator(sample_rate)
        
        self.envelope = ADSREnvelope(sample_rate)
        self.filter = Filter(sample_rate)
        self.is_active = True
        self.age = 0
        self.adsr_generation = -1
        
        self.stereo_mix_buffer = np.zeros((self.synth_state.blocksize, 2), dtype=np.float32)
        
        self.reset(base_frequency, velocity, synth_state, sample_rate)
        self.envelope.note_on()

    def _create_unison_params(self, settings, base_freq):
        if settings.unison_voices == 0:
            return np.array([base_freq * cents_to_ratio(settings.detune_cents)]), np.array([0.5])

        freqs = [base_freq * cents_to_ratio(settings.detune_cents)]
        pans = [0.5]
        num_side_voices = settings.unison_voices
        
        for i in range(1, num_side_voices + 1):
            detune_amount = i * settings.unison_spread_cents / num_side_voices
            pan = 0.5 + ((-1)**i) * i / (num_side_voices + 1) * 0.5
            
            freqs.append(base_freq * cents_to_ratio(settings.detune_cents + detune_amount))
            pans.append(pan)
            
            freqs.append(base_freq * cents_to_ratio(settings.detune_cents - detune_amount))
            pans.append(1.0 - pan)
            
        return np.array(freqs), np.array(pans)

    def note_off(self):
        self.envelope.note_off()

    def reset(self, base_frequency, velocity, synth_state, sample_rate):
        self.base_frequency = base_frequency
        self.velocity_scale = velocity / 127.0
        self.synth_state = synth_state
        self.is_active = True
        self.age = time.time()
        self.envelope.note_on()

        if self.synth_state.osc1.enabled:
            osc1_freqs, osc1_pans = self._create_unison_params(self.synth_state.osc1, self.base_frequency)
            self.osc1.set_unison_params(osc1_freqs, osc1_pans)
        
        if self.synth_state.osc2.enabled:
            osc2_freqs, osc2_pans = self._create_unison_params(self.synth_state.osc2, self.base_frequency)
            self.osc2.set_unison_params(osc2_freqs, osc2_pans)

    def generate_samples_into(self, output_buffer, frames):
        if not self.is_active:
            return

        if self.adsr_generation != self.synth_state.adsr.generation:
            self.envelope.set_params(
                self.synth_state.adsr.attack_s,
                self.synth_state.adsr.decay_s,
                self.synth_state.adsr.sustain_level,
                self.synth_state.adsr.release_s,
                self.synth_state.adsr.curve
            )
            self.adsr_generation = self.synth_state.adsr.generation
        
        env = self.envelope.process(frames)

        if not self.envelope.is_active:
            self.is_active = False
            return

        # --- Mix Oscillators ---
        self.stereo_mix_buffer.fill(0.0)
        if self.synth_state.osc1.enabled:
            waveform_index = WAVEFORMS.index(self.synth_state.osc1.waveform)
            self.osc1.generate_unison_samples_into(self.stereo_mix_buffer, frames, waveform_index, gain=self.synth_state.osc1.gain)
            
        if self.synth_state.osc2.enabled:
            waveform_index = WAVEFORMS.index(self.synth_state.osc2.waveform)
            self.osc2.generate_unison_samples_into(self.stereo_mix_buffer, frames, waveform_index, gain=self.synth_state.osc2.gain, add=True)
        
        # --- Filter ---
        if self.synth_state.filter.enabled:
            filter_type_enum = FT[self.synth_state.filter.filter_type.upper().replace(" ", "_")]
            self.filter.set_params(
                self.synth_state.filter.cutoff,
                self.synth_state.filter.resonance,
                filter_type_enum
            )
            filtered_signal = self.filter.process(self.stereo_mix_buffer)
        else:
            filtered_signal = self.stereo_mix_buffer

        output_buffer += filtered_signal * env * self.velocity_scale
