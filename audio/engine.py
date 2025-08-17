import numpy as np
import logging
from logging_config import *
import sounddevice as sd
from queue import Queue, Empty
import threading
import time
from constants import MAX_UNISON_VOICES, OSCILLATOR_WAVEFORMS as WAVEFORMS
from .oscillator import Oscillator
from .filter import Filter
from .utils import midi_to_freq, soft_clip, poly_voice_process_jit

MAX_VOICES = 32
MAX_EVENTS_PER_BLOCK = 32

def cents_to_ratio(cents):
    return 2**(cents / 1200)

def create_unison_params(settings, base_freq):
    freqs = np.zeros(MAX_UNISON_VOICES, dtype=np.float32)
    pans = np.zeros(MAX_UNISON_VOICES, dtype=np.float32)
    phases = np.zeros(MAX_UNISON_VOICES, dtype=np.float32)
    
    freqs[0] = base_freq * cents_to_ratio(settings.detune_cents)
    pans[0] = 0.5
    phases[0] = 0.0
    num_voices = 1

    if settings.unison_voices > 0:
        freq_list = [freqs[0]]
        pan_list = [pans[0]]
        num_side_voices = settings.unison_voices
        
        for i in range(1, num_side_voices + 1):
            detune_amount = i * settings.unison_spread_cents / num_side_voices
            pan = 0.5 + ((-1)**i) * i / (num_side_voices + 1) * 0.5
            freq_list.append(base_freq * cents_to_ratio(settings.detune_cents + detune_amount))
            pan_list.append(pan)
            freq_list.append(base_freq * cents_to_ratio(settings.detune_cents - detune_amount))
            pan_list.append(1.0 - pan)
        
        num_voices = len(freq_list)
        freqs[:num_voices] = freq_list
        pans[:num_voices] = pan_list
        phases[1:num_voices] = np.random.rand(num_voices - 1) * 1024

    return freqs, pans, phases, num_voices

class AudioEngine:
    def __init__(self, synth_state, envelope_queue, plot_control_queue):
        self.synth_state = synth_state
        self.sample_rate = synth_state.sample_rate
        self.note_event_queue = Queue()
        self.output_buffer = np.zeros((self.synth_state.blocksize, 2), dtype=np.float32)
        
        self.osc_buffers = [np.zeros(self.synth_state.blocksize, dtype=np.float32) for _ in range(2)]
        self.osc_write_idx = 0
        self.osc_lock = threading.Lock()

        self.osc1_wavetable = Oscillator(self.sample_rate).wavetable
        self.osc2_wavetable = Oscillator(self.sample_rate).wavetable
        self.filter = Filter(self.sample_rate)
        self.filter_generation = -1

        self.voice_active_mask = np.zeros(MAX_VOICES, dtype=np.bool_)
        self.voice_notes = np.zeros(MAX_VOICES, dtype=np.int32)
        self.voice_ages = np.zeros(MAX_VOICES, dtype=np.float32)
        self.voice_velocities = np.zeros(MAX_VOICES, dtype=np.float32)
        
        self.osc1_phases = np.zeros((MAX_VOICES, MAX_UNISON_VOICES), dtype=np.float32)
        self.osc1_freqs = np.zeros((MAX_VOICES, MAX_UNISON_VOICES), dtype=np.float32)
        self.osc1_pans = np.zeros((MAX_VOICES, MAX_UNISON_VOICES), dtype=np.float32)
        self.osc1_num_unison = np.ones(MAX_VOICES, dtype=np.int32)

        self.osc2_phases = np.zeros((MAX_VOICES, MAX_UNISON_VOICES), dtype=np.float32)
        self.osc2_freqs = np.zeros((MAX_VOICES, MAX_UNISON_VOICES), dtype=np.float32)
        self.osc2_pans = np.zeros((MAX_VOICES, MAX_UNISON_VOICES), dtype=np.float32)
        self.osc2_num_unison = np.ones(MAX_VOICES, dtype=np.int32)

        self.env_state_int = np.full(MAX_VOICES, 4, dtype=np.int32)
        self.env_level = np.zeros(MAX_VOICES, dtype=np.float32)
        self.env_counter = np.zeros(MAX_VOICES, dtype=np.int32)
        self.env_attack_start_level = np.zeros(MAX_VOICES, dtype=np.float32)
        self.env_release_start_level = np.zeros(MAX_VOICES, dtype=np.float32)

        self.filter_z1 = np.zeros((MAX_VOICES, 2), dtype=np.float32)
        self.filter_z2 = np.zeros((MAX_VOICES, 2), dtype=np.float32)
        self.filter_g = np.zeros(MAX_VOICES, dtype=np.float32)
        self.filter_k = np.zeros(MAX_VOICES, dtype=np.float32)

        self.gain_compensation = 1.0

        self.stream = sd.OutputStream(
            samplerate=self.sample_rate, channels=2, callback=self._audio_callback,
            blocksize=self.synth_state.blocksize, latency=self.synth_state.latency,
            device=getattr(self.synth_state, 'device', None)
        )

    def get_osc_buffer(self):
        with self.osc_lock:
            return self.osc_buffers[1 - self.osc_write_idx]

    def start(self):
        if not self.stream.active:
            self.stream.start()

    def stop(self):
        if self.stream.active:
            self.stream.stop()
            self.stream.close()

    def _find_voice_to_play(self):
        inactive_indices = np.where(~self.voice_active_mask)[0]
        if len(inactive_indices) > 0:
            return inactive_indices[0]

        releasing_indices = np.where(self.env_state_int == 3)[0]
        if len(releasing_indices) > 0:
            return releasing_indices[np.argmin(self.env_level[releasing_indices])]

        return np.argmin(self.voice_ages)

    def _process_note_events(self):
        for _ in range(MAX_EVENTS_PER_BLOCK):
            try:
                event = self.note_event_queue.get_nowait()
                note, velocity = event[1], event[2] if len(event) > 2 else 0
                
                if event[0] == "note_on":
                    v_idx = self._find_voice_to_play()
                    
                    if self.voice_active_mask[v_idx] and self.env_state_int[v_idx] != 3:
                        self.env_release_start_level[v_idx] = self.env_level[v_idx]
                        self.env_state_int[v_idx] = 3
                        self.env_counter[v_idx] = 0
                        
                        new_v_idx = self._find_voice_to_play()
                        if new_v_idx == v_idx:
                            continue
                        v_idx = new_v_idx

                    base_freq = midi_to_freq(note)
                    
                    self.voice_active_mask[v_idx] = True
                    self.voice_notes[v_idx] = note
                    self.voice_ages[v_idx] = time.time()
                    self.voice_velocities[v_idx] = velocity / 127.0
                    
                    self.osc1_freqs[v_idx], self.osc1_pans[v_idx], self.osc1_phases[v_idx], self.osc1_num_unison[v_idx] = create_unison_params(self.synth_state.osc1, base_freq)
                    self.osc2_freqs[v_idx], self.osc2_pans[v_idx], self.osc2_phases[v_idx], self.osc2_num_unison[v_idx] = create_unison_params(self.synth_state.osc2, base_freq)
                    
                    self.env_attack_start_level[v_idx] = self.env_level[v_idx]
                    self.env_state_int[v_idx] = 0
                    self.env_counter[v_idx] = 0
                    
                    self.filter_z1[v_idx].fill(0.0)
                    self.filter_z2[v_idx].fill(0.0)

                elif event[0] == "note_off":
                    for v_idx in range(MAX_VOICES):
                        if self.voice_active_mask[v_idx] and self.voice_notes[v_idx] == note:
                            if self.env_state_int[v_idx] != 4:
                                self.env_release_start_level[v_idx] = self.env_level[v_idx]
                                self.env_state_int[v_idx] = 3
                                self.env_counter[v_idx] = 0
            except Empty:
                break

    def _audio_callback(self, outdata, frames, time_info, status):
        if status: logging.warning(f"Stream status: {status}")
        
        self._process_note_events()
        
        active_indices = np.where(self.voice_active_mask)[0]
        num_active_voices = len(active_indices)

        self.output_buffer.fill(0.0)
        
        if num_active_voices == 0:
            outdata.fill(0.0)
            return

        if self.filter_generation != self.synth_state.filter.generation:
            self.filter.set_params(
                self.synth_state.filter.cutoff,
                self.synth_state.filter.resonance,
                self.synth_state.filter.filter_type
            )
            self.filter_generation = self.synth_state.filter.generation
        
        filter_type_map = {"Low Pass": 0, "High Pass": 1, "Band Pass": 2}
        
        num_non_releasing_voices = len(np.where(self.env_state_int < 3)[0])
        target_gain = 1.0 / np.sqrt(max(1, num_non_releasing_voices))
        self.gain_compensation += 0.1 * (target_gain - self.gain_compensation)

        (
            self.osc1_phases, self.osc2_phases,
            self.env_state_int, self.env_level, self.env_counter,
            self.filter_z1, self.filter_z2, self.filter_g, self.filter_k,
            self.voice_active_mask
        ) = poly_voice_process_jit(
            self.output_buffer, frames, active_indices, self.gain_compensation,
            self.osc1_wavetable, self.osc2_wavetable, self.sample_rate, 1024,
            self.synth_state.osc1.enabled, WAVEFORMS.index(self.synth_state.osc1.waveform), self.synth_state.osc1.gain,
            self.synth_state.osc2.enabled, WAVEFORMS.index(self.synth_state.osc2.waveform), self.synth_state.osc2.gain,
            self.synth_state.adsr.attack_s, self.synth_state.adsr.decay_s, self.synth_state.adsr.sustain_level, self.synth_state.adsr.release_s, self.synth_state.adsr.curve,
            self.synth_state.filter.enabled, self.filter.target_g, self.filter.target_k, filter_type_map[self.synth_state.filter.filter_type],
            self.voice_active_mask, self.voice_notes, self.voice_ages, self.voice_velocities,
            self.osc1_phases, self.osc1_freqs, self.osc1_pans, self.osc1_num_unison,
            self.osc2_phases, self.osc2_freqs, self.osc2_pans, self.osc2_num_unison,
            self.env_state_int, self.env_level, self.env_counter, self.env_attack_start_level, self.env_release_start_level,
            self.filter_z1, self.filter_z2, self.filter_g, self.filter_k
        )

        self.output_buffer *= self.synth_state.master_gain
        outdata[:] = soft_clip(self.output_buffer)
        
        with self.osc_lock:
            self.osc_buffers[self.osc_write_idx][:] = outdata[:, 0]
            self.osc_write_idx = 1 - self.osc_write_idx

    def play_note(self, note, velocity):
        self.note_event_queue.put(("note_on", note, velocity))

    def stop_note(self, note):
        self.note_event_queue.put(("note_off", note))
