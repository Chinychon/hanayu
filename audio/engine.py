import numpy as np
import logging
from logging_config import *
import sounddevice as sd
from queue import Queue, Empty
import threading
import time
from constants import *
from state import SynthState
from .filter import Filter
from .wavetables import WavetableStore
from .morph_modulation import MorphModulation
from .unison_modulation import UnisonModulation
from .utils import midi_to_freq, soft_clip, poly_voice_process_jit

def cents_to_ratio(cents):
    return 2**(cents / 1200)

def create_global_unison_params(global_unison_state, base_freq):
    """Compute per-voice frequencies and pans for global unison.
    Returns (freqs[MAX_UNISON_VOICES], pans[MAX_UNISON_VOICES], num_voices).
    """
    from constants import MAX_UNISON_VOICES  # local import to avoid cycles
    freqs = np.zeros(MAX_UNISON_VOICES, dtype=np.float32)
    pans = np.full(MAX_UNISON_VOICES, 0.5, dtype=np.float32)

    if not getattr(global_unison_state, 'enabled', False):
        freqs[0] = base_freq
        return freqs, pans, 1

    num_voices = int(np.clip(global_unison_state.voices, 1, MAX_UNISON_VOICES))
    detune_cents = float(global_unison_state.detune_cents)
    spread_cents = float(global_unison_state.spread_cents)
    stereo_width = float(global_unison_state.stereo_width)

    if num_voices == 1:
        freqs[0] = base_freq * cents_to_ratio(detune_cents)
        pans[0] = 0.5
        return freqs, pans, 1

    for i in range(num_voices):
        t = 0.0 if num_voices == 1 else i / (num_voices - 1)
        detune = detune_cents + (t - 0.5) * 2.0 * spread_cents
        freqs[i] = base_freq * cents_to_ratio(detune)
        pans[i] = float(np.clip(0.5 + (t - 0.5) * stereo_width, 0.0, 1.0))

    return freqs, pans, num_voices

class AudioEngine:
    def __init__(self, synth_state, envelope_queue, plot_control_queue):
        self.synth_state = synth_state
        self.sample_rate = synth_state.sample_rate
        self.note_event_queue = Queue()
        self.output_buffer = np.zeros((self.synth_state.blocksize, 2), dtype=np.float32)
        self.plot_buffer = np.zeros(self.synth_state.blocksize, dtype=np.float32)
        self.plot_lock = threading.Lock()
        self.wavetable_store = WavetableStore()
        self.osc1_wavetable = self.wavetable_store.wavetable_2d
        self.osc2_wavetable = self.wavetable_store.wavetable_1d_array
        self.filter = Filter(self.sample_rate)
        self.filter2 = Filter(self.sample_rate)
        self.filter_generation = -1
        self.filter2_generation = -1
        self.lfo1_phase = 0.0
        self.lfo2_phase = 0.0
        self.lfo3_phase = 0.0
        self.voice_active_mask = np.zeros(MAX_VOICES, dtype=np.bool_)
        self.voice_notes = np.zeros(MAX_VOICES, dtype=np.int32)
        self.voice_ages = np.zeros(MAX_VOICES, dtype=np.float32)
        self.voice_velocities = np.zeros(MAX_VOICES, dtype=np.float32)
        self.osc1_phases = np.zeros((MAX_VOICES, MAX_UNISON_VOICES), dtype=np.float32)
        self.osc2_phases = np.zeros((MAX_VOICES, MAX_UNISON_VOICES), dtype=np.float32)
        self.sub_osc_phases = np.zeros(MAX_VOICES, dtype=np.float32)
        # Global unison parameters (per voice)
        self.global_unison_freqs = np.zeros((MAX_VOICES, MAX_UNISON_VOICES), dtype=np.float32)
        self.global_unison_pans = np.full((MAX_VOICES, MAX_UNISON_VOICES), 0.5, dtype=np.float32)
        self.global_unison_voices = np.ones(MAX_VOICES, dtype=np.int32)
        # Per-oscillator modulated frequency buffers (derived from global_unison_freqs)
        self.osc1_freqs_mod = np.zeros((MAX_VOICES, MAX_UNISON_VOICES), dtype=np.float32)
        self.osc2_freqs_mod = np.zeros((MAX_VOICES, MAX_UNISON_VOICES), dtype=np.float32)
        self.env_state = np.zeros((MAX_VOICES, 5), dtype=np.float32)
        self.adsr1_env_state = np.zeros((MAX_VOICES, 5), dtype=np.float32)
        self.adsr2_env_state = np.zeros((MAX_VOICES, 5), dtype=np.float32)
        self.filter_state = np.zeros((MAX_VOICES, 6), dtype=np.float32)
        self.filter2_state = np.zeros((MAX_VOICES, 6), dtype=np.float32)
        self.gain_compensation = 1.0
        self.stream = sd.OutputStream(samplerate=self.sample_rate, channels=2, callback=self._audio_callback, blocksize=self.synth_state.blocksize, latency=self.synth_state.latency, device=getattr(self.synth_state, 'device', None))

    def get_plot_buffer(self):
        with self.plot_lock: return self.plot_buffer.copy()
    def start(self):
        if not self.stream.active: self.stream.start()
    def stop(self):
        if self.stream.active: self.stream.stop(); self.stream.close()

    def _find_voice_to_play(self):
        inactive = np.where(~self.voice_active_mask)[0]
        if len(inactive) > 0: return inactive[0]
        releasing = np.where(self.env_state[:, 0] == 3)[0]
        if len(releasing) > 0: return releasing[np.argmin(self.env_state[releasing, 1])]
        return np.argmin(self.voice_ages)

    def _process_note_events(self):
        for _ in range(MAX_EVENTS_PER_BLOCK):
            try:
                event = self.note_event_queue.get_nowait()
                note, velocity = event[1], event[2] if len(event) > 2 else 0
                if event[0] == "note_on":
                    v_idx = self._find_voice_to_play()
                    base_freq = midi_to_freq(note)
                    
                    # Set voice parameters
                    self.voice_active_mask[v_idx] = True
                    self.voice_notes[v_idx] = note
                    self.voice_ages[v_idx] = time.time()
                    self.voice_velocities[v_idx] = velocity / 127.0
                    
                    # Create global unison parameters
                    self.global_unison_freqs[v_idx], self.global_unison_pans[v_idx], self.global_unison_voices[v_idx] = \
                        create_global_unison_params(self.synth_state.global_unison, base_freq)
                    
                    # Reset envelope states
                    self.env_state[v_idx, 3] = self.env_state[v_idx, 1]
                    self.env_state[v_idx, 0] = 0
                    self.env_state[v_idx, 2] = 0
                    
                    self.adsr1_env_state[v_idx, 3] = self.adsr1_env_state[v_idx, 1]
                    self.adsr1_env_state[v_idx, 0] = 0
                    self.adsr1_env_state[v_idx, 2] = 0
                    
                    self.adsr2_env_state[v_idx, 3] = self.adsr2_env_state[v_idx, 1]
                    self.adsr2_env_state[v_idx, 0] = 0
                    self.adsr2_env_state[v_idx, 2] = 0
                    
                    # Reset filter state
                    self.filter_state[v_idx].fill(0.0)
                    
                elif event[0] == "note_off":
                    for v_idx in range(MAX_VOICES):
                        if self.voice_active_mask[v_idx] and self.voice_notes[v_idx] == note:
                            # Trigger release for all envelopes
                            if self.env_state[v_idx, 0] != 4:
                                self.env_state[v_idx, 4] = self.env_state[v_idx, 1]
                                self.env_state[v_idx, 0] = 3
                                self.env_state[v_idx, 2] = 0
                            
                            if self.adsr1_env_state[v_idx, 0] != 4:
                                self.adsr1_env_state[v_idx, 4] = self.adsr1_env_state[v_idx, 1]
                                self.adsr1_env_state[v_idx, 0] = 3
                                self.adsr1_env_state[v_idx, 2] = 0
                            
                            if self.adsr2_env_state[v_idx, 0] != 4:
                                self.adsr2_env_state[v_idx, 4] = self.adsr2_env_state[v_idx, 1]
                                self.adsr2_env_state[v_idx, 0] = 3
                                self.adsr2_env_state[v_idx, 2] = 0
            except Empty: break

    def _apply_modulation_matrix(self):
        """Applies the modulation matrix to get modulated parameter values."""
        s = self.synth_state
        
        # Start with base values
        modulated_params = {
            'osc1_morph_x': s.osc1.morph_x,
            'osc1_morph_y': s.osc1.morph_y,
            'osc2_morph': s.osc2.morph,
            'osc1_gain': s.osc1.gain,
            'osc2_gain': s.osc2.gain,
            'osc1_detune': s.osc1.detune_cents,
            'osc2_detune': s.osc2.detune_cents,
            'osc2_am': s.osc2.am_from_osc1,
            'osc2_fm': s.osc2.fm_from_osc1,
            'lfo1_rate': s.lfo1.rate_hz,
            'lfo2_rate': s.lfo2.rate_hz,
            'lfo3_rate': s.lfo3.rate_hz,
            'filter_g': self.filter.g,
            'filter_R': self.filter.R,
            'filter2_g': self.filter2.g,
            'filter2_R': self.filter2.R,
        }
        
        # Apply modulation from each active route
        for route in s.modulation_matrix:
            if not route.enabled:
                continue
                
            # Get modulation signal based on source
            if route.source.startswith('lfo'):
                if route.source == 'lfo1':
                    mod_signal = self._get_lfo_signal(s.lfo1, self.lfo1_phase)
                    source_amount = s.lfo1.mod_amount * 100.0  # Convert 0-1 to 0-100 range
                elif route.source == 'lfo2':
                    mod_signal = self._get_lfo_signal(s.lfo2, self.lfo2_phase)
                    source_amount = s.lfo2.mod_amount * 100.0  # Convert 0-1 to 0-100 range
                elif route.source == 'lfo3':
                    mod_signal = self._get_lfo_signal(s.lfo3, self.lfo3_phase)
                    source_amount = s.lfo3.mod_amount * 100.0  # Convert 0-1 to 0-100 range
                else:
                    continue
            elif route.source in ('adsr1', 'adsr2', 'amp_adsr'):
                if route.source == 'adsr1':
                    mod_signal = self._get_adsr_level('adsr1')
                    source_amount = abs(s.adsr1.amount)  # Use absolute value and normalize like LFOs
                elif route.source == 'adsr2':
                    mod_signal = self._get_adsr_level('adsr2')
                    source_amount = abs(s.adsr2.amount)  # Use absolute value and normalize like LFOs
                else:  # amp_adsr
                    mod_signal = self._get_adsr_level('amp_adsr')
                    source_amount = abs(s.adsr.amount)  # Use absolute value and normalize like LFOs
            else:
                continue
            
            # Combine source amount and per-route amount (-100..100 each)
            route_amount = route.amount
            scaled_amount = (source_amount / 100.0) * (route_amount / 100.0)
            
            # Apply modulation to target
            if route.target == 'osc1_morph_x':
                modulated_params['osc1_morph_x'] = MorphModulation.apply_morph_modulation(modulated_params['osc1_morph_x'], mod_signal, scaled_amount)
            elif route.target == 'osc1_morph_y':
                modulated_params['osc1_morph_y'] = MorphModulation.apply_morph_modulation(modulated_params['osc1_morph_y'], mod_signal, scaled_amount)
            elif route.target == 'osc2_morph':
                modulated_params['osc2_morph'] = MorphModulation.apply_morph_modulation(modulated_params['osc2_morph'], mod_signal, scaled_amount)
            elif route.target == 'osc1_gain':
                # Gain range 0..1
                base = modulated_params['osc1_gain']
                modulated_params['osc1_gain'] = max(0.0, min(1.0, base + mod_signal * scaled_amount))
            elif route.target == 'osc2_gain':
                base = modulated_params['osc2_gain']
                modulated_params['osc2_gain'] = max(0.0, min(1.0, base + mod_signal * scaled_amount))
            elif route.target == 'osc1_detune':
                # Detune in cents, range -50..50
                base = modulated_params['osc1_detune']
                modulated = base + mod_signal * scaled_amount * 100.0
                if modulated < -50.0: modulated = -50.0
                if modulated > 50.0: modulated = 50.0
                modulated_params['osc1_detune'] = modulated
            elif route.target == 'osc2_detune':
                base = modulated_params['osc2_detune']
                modulated = base + mod_signal * scaled_amount * 100.0
                if modulated < -50.0: modulated = -50.0
                if modulated > 50.0: modulated = 50.0
                modulated_params['osc2_detune'] = modulated
            elif route.target == 'osc2_am':
                base = modulated_params['osc2_am']
                modulated = base + mod_signal * scaled_amount
                if modulated < 0.0: modulated = 0.0
                if modulated > 1.0: modulated = 1.0
                modulated_params['osc2_am'] = modulated
            elif route.target == 'osc2_fm':
                base = modulated_params['osc2_fm']
                modulated = base + mod_signal * scaled_amount
                if modulated < 0.0: modulated = 0.0
                if modulated > 1.0: modulated = 1.0
                modulated_params['osc2_fm'] = modulated
            elif route.target == 'filter_cutoff':
                modulated_params['filter_g'] = self.filter.apply_cutoff_modulation(modulated_params['filter_g'], mod_signal, scaled_amount)
            elif route.target == 'filter_resonance':
                modulated_params['filter_R'] = self.filter.apply_resonance_modulation(modulated_params['filter_R'], mod_signal, scaled_amount)
            elif route.target == 'filter2_cutoff':
                modulated_params['filter2_g'] = self.filter2.apply_cutoff_modulation(modulated_params['filter2_g'], mod_signal, scaled_amount)
            elif route.target == 'filter2_resonance':
                modulated_params['filter2_R'] = self.filter2.apply_resonance_modulation(modulated_params['filter2_R'], mod_signal, scaled_amount)
            elif route.target == 'lfo1_rate':
                base = modulated_params['lfo1_rate']
                # LFO rate range 0.01 .. 20 Hz
                modulated = base + mod_signal * scaled_amount * 10.0
                if modulated < 0.01: modulated = 0.01
                if modulated > 20.0: modulated = 20.0
                modulated_params['lfo1_rate'] = modulated
            elif route.target == 'lfo2_rate':
                base = modulated_params['lfo2_rate']
                modulated = base + mod_signal * scaled_amount * 10.0
                if modulated < 0.01: modulated = 0.01
                if modulated > 20.0: modulated = 20.0
                modulated_params['lfo2_rate'] = modulated
            elif route.target == 'lfo3_rate':
                base = modulated_params['lfo3_rate']
                modulated = base + mod_signal * scaled_amount * 10.0
                if modulated < 0.01: modulated = 0.01
                if modulated > 20.0: modulated = 20.0
                modulated_params['lfo3_rate'] = modulated
        
        return modulated_params
    
    def _get_lfo_signal(self, lfo_state, lfo_phase):
        """Get current LFO signal value"""
        if not lfo_state.enabled:
            return 0.0
        
        # Generate different waveforms based on LFO type
        if lfo_state.waveform == 0:  # Sine
            signal = np.sin(lfo_phase * 2 * np.pi)
        elif lfo_state.waveform == 1:  # Saw
            signal = 2.0 * lfo_phase - 1.0
        elif lfo_state.waveform == 2:  # Square
            signal = 1.0 if lfo_phase < 0.5 else -1.0
        elif lfo_state.waveform == 3:  # Triangle
            signal = 2.0 * abs(2.0 * lfo_phase - 1.0) - 1.0
        else:  # Default to sine
            signal = np.sin(lfo_phase * 2 * np.pi)
        
        # Return raw signal (modulation amount will be applied by the matrix)
        return signal
    
    def _get_adsr_level(self, which):
        """Get ADSR modulation signal for the current block.
        Returns a dynamic signal that changes over time, not a static level.
        """
        if which == 'amp_adsr':
            # Use the main ADSR envelope state
            active_voices = np.where(self.voice_active_mask)[0]
            if len(active_voices) == 0:
                return 0.0
            
            # Get the current envelope level for the most recent voice
            latest_voice = active_voices[np.argmax(self.voice_ages[active_voices])]
            current_level = self.env_state[latest_voice, 1]
            
            # Convert to a modulation signal (-1 to 1 range)
            # Normalize the level to create a dynamic signal
            return (current_level - 0.5) * 2.0
            
        elif which == 'adsr1':
            # Use ADSR1 envelope state
            active_voices = np.where(self.voice_active_mask)[0]
            if len(active_voices) == 0:
                return 0.0
            
            latest_voice = active_voices[np.argmax(self.voice_ages[active_voices])]
            current_level = self.adsr1_env_state[latest_voice, 1]
            
            return (current_level - 0.5) * 2.0
            
        elif which == 'adsr2':
            # Use ADSR2 envelope state
            active_voices = np.where(self.voice_active_mask)[0]
            if len(active_voices) == 0:
                return 0.0
            
            latest_voice = active_voices[np.argmax(self.voice_ages[active_voices])]
            current_level = self.adsr2_env_state[latest_voice, 1]
            
            return (current_level - 0.5) * 2.0
        else:
            return 0.0

    def _apply_global_unison(self, detune_cents, spread_cents, voices):
        """Apply global unison processing with modulated parameters"""
        if not self.synth_state.global_unison.enabled:
            return
            
        # For now, we'll apply a simplified unison effect to the output buffer
        # In a full implementation, this would be done per-voice in the JIT
        # But for now, we'll apply it to the final output
        
        # Apply stereo width based on spread
        stereo_width = self.synth_state.global_unison.stereo_width
        left_gain = 1.0 - stereo_width * 0.5
        right_gain = 1.0 + stereo_width * 0.5
        
        # Apply detune and spread effects (simplified)
        # This is a basic implementation - in reality, unison should be per-voice
        self.output_buffer[:, 0] *= left_gain
        self.output_buffer[:, 1] *= right_gain

    def _audio_callback(self, outdata, frames, time_info, status):
        if status: logging.warning(f"Stream status: {status}")
        self._process_note_events()
        active_indices = np.where(self.voice_active_mask)[0]
        if len(active_indices) == 0:
            outdata.fill(0.0)
            return
        self.output_buffer.fill(0.0)
        
        # Update filter if needed
        if self.filter_generation != self.synth_state.filter.generation:
            self.filter.set_params(self.synth_state.filter.cutoff, self.synth_state.filter.resonance, self.synth_state.filter.filter_type)
            self.filter_generation = self.synth_state.filter.generation
        
        # Update filter2 if needed
        if self.filter2_generation != self.synth_state.filter2.generation:
            self.filter2.set_params(self.synth_state.filter2.cutoff, self.synth_state.filter2.resonance, self.synth_state.filter2.filter_type)
            self.filter2_generation = self.synth_state.filter2.generation
        
        # Calculate gain compensation
        num_non_releasing = len(np.where(self.env_state[:, 0] < 3)[0])
        target_gain = 1.0 / np.sqrt(max(1, num_non_releasing))
        self.gain_compensation += GAIN_COMPENSATION_SMOOTHING * (target_gain - self.gain_compensation)

        s = self.synth_state
        osc1, osc2, adsr, flt = s.osc1, s.osc2, s.adsr, s.filter
        lfo1, lfo2, lfo3 = s.lfo1, s.lfo2, s.lfo3
        adsr1, adsr2 = s.adsr1, s.adsr2
        
        # Get wavetable indices
        wave_a_idx = self.wavetable_store.wavetable_1d_names.index(osc2.wave_a)
        wave_b_idx = self.wavetable_store.wavetable_1d_names.index(osc2.wave_b)
        
        # Apply modulation matrix to get modulated parameters
        modulated_params = self._apply_modulation_matrix()
        
        # Prepare parameters for JIT function - use modulated values
        osc1_params = (osc1.enabled, modulated_params['osc1_gain'], modulated_params['osc1_morph_x'], modulated_params['osc1_morph_y'], osc1.sub_osc_enabled, osc1.sub_osc_gain)
        osc2_params = (osc2.enabled, modulated_params['osc2_gain'], wave_a_idx, wave_b_idx, modulated_params['osc2_am'], modulated_params['osc2_fm'], modulated_params['osc2_morph'])
        lfo1_params = (lfo1.enabled, LFO_WAVEFORM_MAP[lfo1.waveform], self.lfo1_phase, modulated_params['lfo1_rate'], lfo1.mod_amount, lfo1.amount)
        lfo2_params = (lfo2.enabled, LFO_WAVEFORM_MAP[lfo2.waveform], self.lfo2_phase, modulated_params['lfo2_rate'], lfo2.mod_amount, lfo2.amount)
        lfo3_params = (lfo3.enabled, LFO_WAVEFORM_MAP[lfo3.waveform], self.lfo3_phase, modulated_params['lfo3_rate'], lfo3.mod_amount, lfo3.amount)
        adsr_params = (adsr.attack_s, adsr.decay_s, adsr.sustain_level, adsr.release_s, adsr.curve)
        adsr1_params = (adsr1.enabled, adsr1.attack_s, adsr1.decay_s, adsr1.sustain_level, adsr1.release_s, adsr1.curve, adsr1.amount)
        adsr2_params = (adsr2.enabled, adsr2.attack_s, adsr2.decay_s, adsr2.sustain_level, adsr2.release_s, adsr2.curve, adsr2.amount)
        # Prepare filter parameters with modulation
        filter_params = (flt.enabled, modulated_params['filter_g'], modulated_params['filter_R'], {"Low Pass": 0, "High Pass": 1, "Band Pass": 2}[flt.filter_type])
        filter2_params = (s.filter2.enabled, modulated_params['filter2_g'], modulated_params['filter2_R'], {"Low Pass": 0, "High Pass": 1, "Band Pass": 2}[s.filter2.filter_type])

        # Call the JIT function for all processing
        # Apply per-osc detune to unison freqs (in-place arrays for JIT)
        detune1_ratio = 2 ** (modulated_params['osc1_detune'] / 1200.0)
        detune2_ratio = 2 ** (modulated_params['osc2_detune'] / 1200.0)
        for v_idx in active_indices:
            self.osc1_freqs_mod[v_idx, :] = self.global_unison_freqs[v_idx, :] * detune1_ratio
            self.osc2_freqs_mod[v_idx, :] = self.global_unison_freqs[v_idx, :] * detune2_ratio

        (self.lfo1_phase, self.lfo2_phase, self.lfo3_phase, 
         self.osc1_phases, self.osc2_phases, self.sub_osc_phases, 
         self.env_state, self.adsr1_env_state, self.adsr2_env_state, self.filter_state, 
         self.filter2_state, self.voice_active_mask) = poly_voice_process_jit(
            self.output_buffer, frames, active_indices, self.gain_compensation,
            self.osc1_wavetable, self.osc2_wavetable, self.sample_rate,
            osc1_params, osc2_params, lfo1_params, lfo2_params, lfo3_params, 
            adsr_params, adsr1_params, adsr2_params, filter_params, filter2_params,
            {"series": 0, "parallel": 1}[s.filter_routing.routing_mode],
            self.voice_active_mask, self.voice_notes, self.voice_ages, self.voice_velocities,
            self.osc1_phases, self.osc1_freqs_mod, self.global_unison_pans, self.global_unison_voices,
            self.osc2_phases, self.osc2_freqs_mod, self.global_unison_pans, self.global_unison_voices,
            self.sub_osc_phases, self.env_state, self.adsr1_env_state, self.adsr2_env_state, self.filter_state, self.filter2_state
        )

        # Apply master gain to the output buffer
        self.output_buffer *= s.master_gain
        
        # Copy to output and apply soft clipping
        outdata[:] = soft_clip(self.output_buffer)
        
        # Update plot buffer
        with self.plot_lock: 
            self.plot_buffer[:] = outdata[:, 0]

    def play_note(self, note, velocity): self.note_event_queue.put(("note_on", note, velocity))
    def stop_note(self, note): self.note_event_queue.put(("note_off", note))