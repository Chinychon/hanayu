import sys
import logging
from logging_config import *
from PySide6.QtWidgets import QApplication, QMainWindow, QWidget, QVBoxLayout
from PySide6.QtCore import QTimer
from audio.engine import AudioEngine
from midi.handler import MidiHandler
from audio.utils import poly_voice_process_jit, soft_clip
from state import SynthState
from ui.oscilloscope import OscilloscopeWidget
from ui.synth_ui import SynthUI
from queue import Empty, Queue
import numpy as np
from constants import MAX_UNISON_VOICES, MAX_VOICES

class SynthApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Hanayu Wavetable Synthesizer")
        # Optimize window size for 1920x1080 screens
        self.setGeometry(60, 90, 1800, 900)  # Leave margin for taskbar/window decorations

        self.synth_state = SynthState()
        self.envelope_queue = Queue()
        self.plot_control_queue = Queue()
        self.audio_engine = AudioEngine(self.synth_state, self.envelope_queue, self.plot_control_queue)

        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.layout = QVBoxLayout(self.central_widget)

        self.synth_ui = SynthUI(self.synth_state)
        self.layout.addWidget(self.synth_ui)

        self.oscilloscope = OscilloscopeWidget()
        self.layout.addWidget(self.oscilloscope)

        self.midi_handler = MidiHandler(
            note_on_callback=self.handle_note_on,
            note_off_callback=self.handle_note_off
        )
        
        self.timer = QTimer(self)
        self.timer.setInterval(16) # ~60 FPS
        self.timer.timeout.connect(self.update_ui)

        self.warm_up_jit()

    def warm_up_jit(self):
        """ W-w-w-warm up the JIT """
        frames = 128
        output_buffer = np.zeros((frames, 2), dtype=np.float32)
        dummy_active_indices = np.array([0], dtype=np.int32)
        dummy_voice_active_mask = np.zeros(MAX_VOICES, dtype=np.bool_)
        dummy_voice_active_mask[0] = True
        dummy_voice_notes = np.zeros(MAX_VOICES, dtype=np.int32)
        dummy_voice_ages = np.zeros(MAX_VOICES, dtype=np.float32)
        dummy_voice_velocities = np.zeros(MAX_VOICES, dtype=np.float32)
        dummy_voice_velocities[0] = 1.0
        dummy_osc_phases = np.zeros((MAX_VOICES, MAX_UNISON_VOICES), dtype=np.float32)
        dummy_osc_freqs = np.zeros((MAX_VOICES, MAX_UNISON_VOICES), dtype=np.float32)
        dummy_osc_pans = np.zeros((MAX_VOICES, MAX_UNISON_VOICES), dtype=np.float32)
        dummy_osc_num_unison = np.ones(MAX_VOICES, dtype=np.int32)
        dummy_env_state = np.zeros((MAX_VOICES, 5), dtype=np.float32)
        dummy_adsr1_env_state = np.zeros((MAX_VOICES, 5), dtype=np.float32)
        dummy_adsr2_env_state = np.zeros((MAX_VOICES, 5), dtype=np.float32)
        dummy_filter_state = np.zeros((MAX_VOICES, 6), dtype=np.float32)
        dummy_filter2_state = np.zeros((MAX_VOICES, 6), dtype=np.float32)
        dummy_sub_osc_phases = np.zeros(MAX_VOICES, dtype=np.float32)

        osc1_params = (True, 0.5, 0.5, 0.5, False, 0.5)
        osc2_params = (True, 0.5, 0, 1, 0.0, 0.0, 0.0)
        lfo1_params = (True, 0, 0.0, 1.0, 0.0, 0.0)
        lfo2_params = (True, 0, 0.0, 1.0, 0.0, 0.0)
        lfo3_params = (True, 0, 0.0, 1.0, 0.0, 0.0)
        adsr_params = (0.01, 0.1, 0.7, 0.2, 0.5)
        adsr1_params = (True, 0.1, 0.2, 0.5, 0.3, 0.5, 0.0)
        adsr2_params = (True, 0.1, 0.2, 0.5, 0.3, 0.5, 0.0)
        filter_params = (True, 0.5, 0.5, 0)
        filter2_params = (True, 0.5, 0.5, 0)

        poly_voice_process_jit(
            output_buffer, frames, dummy_active_indices, np.float32(1.0),
            self.audio_engine.osc1_wavetable, self.audio_engine.osc2_wavetable, 44100,
            osc1_params, osc2_params, lfo1_params, lfo2_params, lfo3_params, 
            adsr_params, adsr1_params, adsr2_params, filter_params, filter2_params, 0,  # 0 = series mode
            dummy_voice_active_mask, dummy_voice_notes, dummy_voice_ages, dummy_voice_velocities,
            dummy_osc_phases, dummy_osc_freqs, dummy_osc_pans, dummy_osc_num_unison,
            dummy_osc_phases, dummy_osc_freqs, dummy_osc_pans, dummy_osc_num_unison,
            dummy_sub_osc_phases,
            dummy_env_state, dummy_adsr1_env_state, dummy_adsr2_env_state, dummy_filter_state, dummy_filter2_state
        )
        soft_clip(output_buffer)
        logging.info("JIT compiler warmed up.")

    def start_engines(self):
        self.midi_handler.start_listening()
        self.audio_engine.start()
        self.timer.start()

    def update_ui(self):
        audio_data = self.audio_engine.get_plot_buffer()
        if audio_data is not None:
            self.oscilloscope.update_plot(audio_data)

    def handle_note_on(self, note, velocity):
        self.audio_engine.play_note(note, velocity)

    def handle_note_off(self, note):
        self.audio_engine.stop_note(note)

    def closeEvent(self, event):
        self.timer.stop()
        self.audio_engine.stop()
        self.midi_handler.stop_listening()
        self.midi_handler.close_port()
        event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    with open("stylesheet.qss", "r") as f:
        app.setStyleSheet(f.read())
    window = SynthApp()
    window.show()
    
    QTimer.singleShot(100, window.start_engines)
    
    sys.exit(app.exec())