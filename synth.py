import customtkinter as ctk
from audio.engine import AudioEngine
from midi.handler import MidiHandler, midi_to_freq
from ui.oscillator_panel import OscillatorPanel
from ui.adsr_panel import ADSRPanel
from state import SynthState
from ui import theme

class SynthApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Polyphonic Synthesizer")
        self.geometry("1100x750")
        ctk.set_appearance_mode("dark")

        # Create the central state object
        self.state = SynthState()

        self.audio_engine = AudioEngine(self.state)
        self.midi_handler = MidiHandler(
            note_on_callback=self.handle_note_on,
            note_off_callback=self.handle_note_off
        )

        self.main_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.main_frame.pack(padx=theme.PADDING, pady=theme.PADDING, fill="both", expand=True)
        self.main_frame.grid_columnconfigure((0, 1), weight=1)
        self.main_frame.grid_rowconfigure(0, weight=1)

        self.osc1_panel = OscillatorPanel(self.main_frame, osc_num=1, title="Oscillator 1", state=self.state, audio_engine=self.audio_engine, corner_radius=theme.CORNER_RADIUS)
        self.osc1_panel.grid(row=0, column=0, padx=theme.PADDING, pady=theme.PADDING, sticky="nsew")
        
        self.osc2_panel = OscillatorPanel(self.main_frame, osc_num=2, title="Oscillator 2", state=self.state, audio_engine=self.audio_engine, corner_radius=theme.CORNER_RADIUS)
        self.osc2_panel.grid(row=0, column=1, padx=theme.PADDING, pady=theme.PADDING, sticky="nsew")

        adsr_frame = ADSRPanel(self, state=self.state, corner_radius=0)
        adsr_frame.pack(padx=theme.PADDING, pady=theme.PADDING, fill="x", side="bottom")

        self.midi_handler.start_listening()
        self.protocol("WM_DELETE_WINDOW", self.on_closing)

    def handle_note_on(self, note, velocity):
        self.audio_engine.play_note(midi_to_freq(note), velocity)

    def handle_note_off(self, note):
        self.audio_engine.stop_note(midi_to_freq(note))

    def on_closing(self):
        if self.audio_engine.stream:
            self.audio_engine.stream.stop()
            self.audio_engine.stream.close()
        self.midi_handler.stop_listening()
        self.midi_handler.close_port()
        self.destroy()

if __name__ == "__main__":
    app = SynthApp()
    app.mainloop()