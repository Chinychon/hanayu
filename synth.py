import sys
import logging
from logging_config import *
from PySide6.QtWidgets import QApplication, QMainWindow, QWidget, QVBoxLayout
from PySide6.QtCore import QTimer
from audio.engine import AudioEngine
from midi.handler import MidiHandler
from audio.utils import midi_to_freq
from state import SynthState
from ui.oscilloscope import OscilloscopeWidget
from ui.synth_ui import SynthUI
from queue import Empty, Queue
import numpy as np

osc_display_buffer = 512  # Set this to any value you want for the oscilloscope

class SynthApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Hanayu Synthesizer")
        self.setGeometry(100, 100, 1200, 800)

        self.synth_state = SynthState()
        self.envelope_queue = Queue()
        self.plot_control_queue = Queue()
        self.audio_engine = AudioEngine(self.synth_state, self.envelope_queue, self.plot_control_queue)

        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.layout = QVBoxLayout(self.central_widget)

        self.synth_ui = SynthUI(self.synth_state, self.envelope_queue, self.plot_control_queue)
        self.layout.addWidget(self.synth_ui)

        self.oscilloscope = OscilloscopeWidget(display_buffer=osc_display_buffer)
        self.layout.addWidget(self.oscilloscope)

        self.midi_handler = MidiHandler(
            note_on_callback=self.handle_note_on,
            note_off_callback=self.handle_note_off
        )
        
        self.timer = QTimer(self)
        self.timer.setInterval(16) # ~60 FPS
        self.timer.timeout.connect(self.update_ui)

    def start_engines(self):
        """Start the background threads after the main window is shown."""
        self.midi_handler.start_listening()
        self.audio_engine.start()
        self.timer.start()

    def update_ui(self):
        """Pulls data from the audio engine's buffer and updates the UI."""
        audio_data = self.audio_engine.get_osc_buffer()
        if audio_data is not None:
            try:
                self.oscilloscope.update_plot(audio_data)
            except Exception as e:
                logging.error(f"Oscilloscope plot error: {repr(e)}")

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
    window = SynthApp()
    window.show()
    
    QTimer.singleShot(100, window.start_engines)
    
    sys.exit(app.exec())
