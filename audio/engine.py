import numpy as np
import sounddevice as sd
from .voice import Voice

class AudioEngine:
    def __init__(self, state, sample_rate=48000):
        self.state = state
        self.sample_rate = sample_rate
        self.stream = None
        self.voices = []

    def _audio_callback(self, outdata, frames, time, status):
        if status:
            print(f"Stream status: {status}")
        
        self.voices = [v for v in self.voices if v.is_active]
        
        total_osc1_output = np.zeros((frames, 2))
        total_osc2_output = np.zeros((frames, 2))

        if self.voices:
            for voice in self.voices:
                osc1_samples, osc2_samples = voice.generate_samples(frames)
                total_osc1_output += osc1_samples
                total_osc2_output += osc2_samples
        
        total_osc1_output *= self.state.osc1.gain
        total_osc2_output *= self.state.osc2.gain
        
        mixed_output = total_osc1_output + total_osc2_output
        
        final_output = np.tanh(mixed_output)

        outdata[:] = final_output.astype(np.float32)

    def play_note(self, frequency, velocity):
        # Pass the current state to the new voice
        voice = Voice(frequency, velocity, self.state, self.sample_rate)
        self.voices.append(voice)

        if self.stream is None:
            try:
                self.stream = sd.OutputStream(
                    samplerate=self.sample_rate, channels=2,
                    callback=self._audio_callback, blocksize=512
                )
                self.stream.start()
            except Exception as e:
                print(f"Error starting audio stream: {e}")

    def stop_note(self, frequency):
        for v in self.voices:
            if abs(v.base_frequency - frequency) < 1e-6:
                v.note_off()

    def get_waveform_table(self, osc_num):
        from .oscillator import Oscillator
        waveform = self.state.osc1.waveform if osc_num == 1 else self.state.osc2.waveform
        temp_osc = Oscillator(self.sample_rate, waveform=waveform)
        return temp_osc.wavetable