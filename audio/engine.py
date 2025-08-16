import numpy as np
import logging
from logging_config import *  # noqa: F403
import sounddevice as sd
from .voice import Voice
from .utils import midi_to_freq, soft_clip
from queue import Queue, Empty, Full
import threading

MAX_VOICES = 32
MAX_EVENTS_PER_BLOCK = 32

class AudioEngine:
    def __init__(self, synth_state, envelope_queue, plot_control_queue):
        self.synth_state = synth_state
        self.sample_rate = synth_state.sample_rate
        
        self._all_voices = [Voice(0, 0, self.synth_state, self.sample_rate) for _ in range(MAX_VOICES)]
        self.active_voices = []
        self.inactive_voices = self._all_voices[:]
        
        self.note_event_queue = Queue()
        self.output_buffer = np.zeros((self.synth_state.blocksize, 2), dtype=np.float32)
        
        # Oscilloscope double buffer
        self.osc_buffers = [
            np.zeros(self.synth_state.blocksize, dtype=np.float32),
            np.zeros(self.synth_state.blocksize, dtype=np.float32)
        ]
        self.osc_write_idx = 0
        self.osc_lock = threading.Lock()

        stream_kwargs = dict(
            samplerate=self.synth_state.sample_rate,
            channels=2,
            callback=self._audio_callback,
            blocksize=self.synth_state.blocksize,
            latency=self.synth_state.latency,
            device=self.synth_state.device if hasattr(self.synth_state, 'device') else None
        )
        self.stream = sd.OutputStream(**stream_kwargs)

    def get_osc_buffer(self):
        with self.osc_lock:
            read_idx = 1 - self.osc_write_idx
            return self.osc_buffers[read_idx]

    def start(self):
        if self.stream and not self.stream.active:
            try:
                self.stream.start()
                logging.info("Audio stream started successfully.")
            except Exception as e:
                logging.error(f"Error starting audio stream: {e}")

    def stop(self):
        if self.stream and self.stream.active:
            self.stream.stop()
            self.stream.close()
            logging.info("Audio stream stopped.")

    def _find_voice_to_play(self):
        if self.inactive_voices:
            voice = self.inactive_voices.pop()
            self.active_voices.append(voice)
            return voice
        else:
            # Steal the oldest voice from the active list
            return min(self.active_voices, key=lambda v: v.age)

    def _process_note_events(self):
        for _ in range(MAX_EVENTS_PER_BLOCK):
            try:
                event = self.note_event_queue.get_nowait()
                note, velocity = event[1], event[2] if len(event) > 2 else 0
                
                if event[0] == "note_on":
                    frequency = midi_to_freq(note)
                    voice_to_play = self._find_voice_to_play()
                    voice_to_play.reset(frequency, velocity, self.synth_state, self.sample_rate)
                    voice_to_play.note = note
                elif event[0] == "note_off":
                    for v in self.active_voices:
                        if v.note == note and v.is_active:
                            v.note_off()
            except Empty:
                break

    def _audio_callback(self, outdata, frames, time_info, status):
        if status:
            logging.warning(f"Stream status: {status}")
        
        self._process_note_events()

        self.output_buffer.fill(0.0)
        
        if not self.active_voices:
            outdata.fill(0.0)
            return

        for voice in self.active_voices:
            voice.generate_samples_into(self.output_buffer, frames)
        
        # More musical gain scaling
        if len(self.active_voices) > 1:
            self.output_buffer /= np.sqrt(len(self.active_voices))

        # Apply master gain
        self.output_buffer *= self.synth_state.master_gain

        # Soft clipping limiter
        outdata[:] = soft_clip(self.output_buffer)
        
        # Write to oscilloscope buffer and swap
        write_buf = self.osc_buffers[self.osc_write_idx]
        write_buf[:] = outdata[:, 0]
        with self.osc_lock:
            self.osc_write_idx = 1 - self.osc_write_idx
            
        # Reap dead voices
        still_active = []
        for voice in self.active_voices:
            if voice.is_active:
                still_active.append(voice)
            else:
                self.inactive_voices.append(voice)
        self.active_voices = still_active

    def play_note(self, note, velocity):
        self.note_event_queue.put(("note_on", note, velocity))

    def stop_note(self, note):
        self.note_event_queue.put(("note_off", note))
