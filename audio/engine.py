import numpy as np
import logging
from logging_config import *
import sounddevice as sd
from queue import Queue, Empty
import threading
import time
from constants import MAX_UNISON_VOICES
from .wavetables import wavetable_store
from .filter import Filter
from .utils import midi_to_freq, soft_clip, poly_voice_process_jit
from state import LfoWaveform

MAX_VOICES = 32
MAX_EVENTS_PER_BLOCK = 32
LFO_WAVEFORM_MAP = {wave: i for i, wave in enumerate(LfoWaveform.__args__)}

def cents_to_ratio(cents):
    return 2**(cents / 1200)

def create_unison_params(settings, base_freq):
    freqs = np.zeros(MAX_UNISON_VOICES, dtype=np.float32)
    pans = np.zeros(MAX_UNISON_VOICES, dtype=np.float32)
    num_voices = settings.unison_voices
    if num_voices == 1:
        freqs[0], pans[0] = base_freq, 0.5
        return freqs, pans, 1
    detune_cents, spread_cents = settings.detune_cents, settings.unison_spread_cents
    freqs[0], pans[0] = base_freq * cents_to_ratio(detune_cents), 0.5
    for i in range(1, num_voices):
        detune_amount = (i / (num_voices - 1) - 0.5) * 2 * spread_cents
        pan = 0.5 + (i / (num_voices - 1) - 0.5)
        freqs[i] = base_freq * cents_to_ratio(detune_cents + detune_amount)
        pans[i] = pan
    return freqs, pans, num_voices

class AudioEngine:
    def __init__(self, synth_state, envelope_queue, plot_control_queue):
        self.synth_state = synth_state
        self.sample_rate = synth_state.sample_rate
        self.note_event_queue = Queue()
        self.output_buffer = np.zeros((self.synth_state.blocksize, 2), dtype=np.float32)
        self.plot_buffer = np.zeros(self.synth_state.blocksize, dtype=np.float32)
        self.plot_lock = threading.Lock()
        self.osc1_wavetable = wavetable_store.wavetable_2d
        self.osc2_wavetable = wavetable_store.wavetable_1d_array
        self.filter = Filter(self.sample_rate)
        self.filter_generation = -1
        self.lfo_filter_phase = 0.0
        self.lfo_osc1_x_phase = 0.0
        self.lfo_osc1_y_phase = 0.0
        self.voice_active_mask = np.zeros(MAX_VOICES, dtype=np.bool_)
        self.voice_notes = np.zeros(MAX_VOICES, dtype=np.int32)
        self.voice_ages = np.zeros(MAX_VOICES, dtype=np.float32)
        self.voice_velocities = np.zeros(MAX_VOICES, dtype=np.float32)
        self.osc1_phases = np.zeros((MAX_VOICES, MAX_UNISON_VOICES), dtype=np.float32)
        self.osc1_freqs = np.zeros((MAX_VOICES, MAX_UNISON_VOICES), dtype=np.float32)
        self.osc1_pans = np.zeros((MAX_VOICES, MAX_UNISON_VOICES), dtype=np.float32)
        self.osc1_num_unison = np.ones(MAX_VOICES, dtype=np.int32)
        self.sub_osc_phases = np.zeros(MAX_VOICES, dtype=np.float32)
        self.osc2_phases = np.zeros((MAX_VOICES, MAX_UNISON_VOICES), dtype=np.float32)
        self.osc2_freqs = np.zeros((MAX_VOICES, MAX_UNISON_VOICES), dtype=np.float32)
        self.osc2_pans = np.zeros((MAX_VOICES, MAX_UNISON_VOICES), dtype=np.float32)
        self.osc2_num_unison = np.ones(MAX_VOICES, dtype=np.int32)
        self.env_state = np.zeros((MAX_VOICES, 5), dtype=np.float32)
        self.env_state[:, 0] = 4
        self.morph_env_state = np.zeros((MAX_VOICES, 5), dtype=np.float32)
        self.morph_env_state[:, 0] = 4
        self.filter_state = np.zeros((MAX_VOICES, 6), dtype=np.float32)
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
                    self.voice_active_mask[v_idx], self.voice_notes[v_idx], self.voice_ages[v_idx], self.voice_velocities[v_idx] = True, note, time.time(), velocity / 127.0
                    self.osc1_freqs[v_idx], self.osc1_pans[v_idx], self.osc1_num_unison[v_idx] = create_unison_params(self.synth_state.osc1, base_freq)
                    self.osc2_freqs[v_idx], self.osc2_pans[v_idx], self.osc2_num_unison[v_idx] = create_unison_params(self.synth_state.osc2, base_freq)
                    self.env_state[v_idx, 3], self.env_state[v_idx, 0], self.env_state[v_idx, 2] = self.env_state[v_idx, 1], 0, 0
                    self.morph_env_state[v_idx, 3], self.morph_env_state[v_idx, 0], self.morph_env_state[v_idx, 2] = self.morph_env_state[v_idx, 1], 0, 0
                    self.filter_state[v_idx].fill(0.0)
                elif event[0] == "note_off":
                    for v_idx in range(MAX_VOICES):
                        if self.voice_active_mask[v_idx] and self.voice_notes[v_idx] == note:
                            if self.env_state[v_idx, 0] != 4:
                                self.env_state[v_idx, 4], self.env_state[v_idx, 0], self.env_state[v_idx, 2] = self.env_state[v_idx, 1], 3, 0
                            if self.morph_env_state[v_idx, 0] != 4:
                                self.morph_env_state[v_idx, 4], self.morph_env_state[v_idx, 0], self.morph_env_state[v_idx, 2] = self.morph_env_state[v_idx, 1], 3, 0
            except Empty: break

    def _audio_callback(self, outdata, frames, time_info, status):
        if status: logging.warning(f"Stream status: {status}")
        self._process_note_events()
        active_indices = np.where(self.voice_active_mask)[0]
        if len(active_indices) == 0:
            outdata.fill(0.0)
            return
        self.output_buffer.fill(0.0)
        if self.filter_generation != self.synth_state.filter.generation:
            self.filter.set_params(self.synth_state.filter.cutoff, self.synth_state.filter.resonance, self.synth_state.filter.filter_type)
            self.filter_generation = self.synth_state.filter.generation
        
        num_non_releasing = len(np.where(self.env_state[:, 0] < 3)[0])
        target_gain = 1.0 / np.sqrt(max(1, num_non_releasing))
        self.gain_compensation += 0.1 * (target_gain - self.gain_compensation)

        s = self.synth_state
        osc1, osc2, adsr, morph_adsr, flt = s.osc1, s.osc2, s.adsr, s.morph_adsr, s.filter
        lfo_filter, lfo_osc1_x, lfo_osc1_y = s.lfo_filter, s.lfo_osc1_x, s.lfo_osc1_y
        wave_a_idx = wavetable_store.wavetable_1d_names.index(osc2.wave_a)
        wave_b_idx = wavetable_store.wavetable_1d_names.index(osc2.wave_b)
        
        osc1_params = (osc1.enabled, osc1.gain, osc1.morph_x, osc1.morph_y, osc1.sub_osc_enabled, osc1.sub_osc_gain)
        osc2_params = (osc2.enabled, osc2.gain, wave_a_idx, wave_b_idx, osc2.am_from_osc1, osc2.fm_from_osc1, osc2.morph)
        lfo_filter_params = (lfo_filter.enabled, LFO_WAVEFORM_MAP[lfo_filter.waveform], self.lfo_filter_phase, lfo_filter.rate_hz, lfo_filter.mod_amount)
        lfo_osc1_x_params = (lfo_osc1_x.enabled, LFO_WAVEFORM_MAP[lfo_osc1_x.waveform], self.lfo_osc1_x_phase, lfo_osc1_x.rate_hz, lfo_osc1_x.mod_amount)
        lfo_osc1_y_params = (lfo_osc1_y.enabled, LFO_WAVEFORM_MAP[lfo_osc1_y.waveform], self.lfo_osc1_y_phase, lfo_osc1_y.rate_hz, lfo_osc1_y.mod_amount)
        adsr_params = (adsr.attack_s, adsr.decay_s, adsr.sustain_level, adsr.release_s, adsr.curve)
        morph_adsr_params = (morph_adsr.enabled, morph_adsr.attack_s, morph_adsr.decay_s, morph_adsr.sustain_level, morph_adsr.release_s, morph_adsr.curve)
        filter_params = (flt.enabled, self.filter.g, self.filter.R, {"Low Pass": 0, "High Pass": 1, "Band Pass": 2}[flt.filter_type])

        self.lfo_filter_phase, self.lfo_osc1_x_phase, self.lfo_osc1_y_phase, self.osc1_phases, self.osc2_phases, self.sub_osc_phases, self.env_state, self.morph_env_state, self.filter_state, self.voice_active_mask = poly_voice_process_jit(
            self.output_buffer, frames, active_indices, self.gain_compensation,
            self.osc1_wavetable, self.osc2_wavetable, self.sample_rate,
            osc1_params, osc2_params, lfo_filter_params, lfo_osc1_x_params, lfo_osc1_y_params, adsr_params, morph_adsr_params, filter_params,
            self.voice_active_mask, self.voice_notes, self.voice_ages, self.voice_velocities,
            self.osc1_phases, self.osc1_freqs, self.osc1_pans, self.osc1_num_unison,
            self.osc2_phases, self.osc2_freqs, self.osc2_pans, self.osc2_num_unison,
            self.sub_osc_phases, self.env_state, self.morph_env_state, self.filter_state
        )

        self.output_buffer *= self.synth_state.master_gain
        outdata[:] = soft_clip(self.output_buffer)
        with self.plot_lock: self.plot_buffer[:] = outdata[:, 0]

    def play_note(self, note, velocity): self.note_event_queue.put(("note_on", note, velocity))
    def stop_note(self, note): self.note_event_queue.put(("note_off", note))