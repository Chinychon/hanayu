import mido
import threading
import time

def midi_to_freq(note, tuning=440.0):
    """Converts a MIDI note number to a frequency."""
    return (tuning / 32) * (2 ** ((note - 9) / 12))

class MidiHandler:
    def __init__(self, note_on_callback=None, note_off_callback=None):
        self.note_on_callback = note_on_callback
        self.note_off_callback = note_off_callback
        self.port = None
        self.listening = False
        self.thread = None

        try:
            port_names = mido.get_input_names()
            print(f"Available MIDI ports: {port_names}")
            if port_names:
                # Try to open a port that is not 'Midi Through'
                for name in port_names:
                    if "through" not in name.lower():
                        self.port = mido.open_input(name)
                        print(f"Opened MIDI port: {name}")
                        break
                if self.port is None: # If all ports have "through", just open the first one
                    self.port = mido.open_input(port_names[0])
                    print(f"Opened MIDI port: {port_names[0]}")
            else:
                print("No MIDI ports found.")
        except Exception as e:
            print(f"Error initializing MIDI: {e}")

    def _listen(self):
        while self.listening and self.port:
            for msg in self.port.iter_pending():
                if msg.type == 'note_on' and msg.velocity > 0:
                    if self.note_on_callback:
                        self.note_on_callback(msg.note, msg.velocity)
                elif msg.type == 'note_off' or (msg.type == 'note_on' and msg.velocity == 0):
                    if self.note_off_callback:
                        self.note_off_callback(msg.note)
            time.sleep(0.001)

    def start_listening(self):
        if self.port and not self.listening:
            self.listening = True
            self.thread = threading.Thread(target=self._listen)
            self.thread.daemon = True
            self.thread.start()
            print("MIDI listener started.")

    def stop_listening(self):
        self.listening = False
        if self.thread:
            self.thread.join()
        print("MIDI listener stopped.")

    def close_port(self):
        if self.port:
            self.port.close()
            print("MIDI port closed.")
