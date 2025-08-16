import mido
import logging
from logging_config import *  # noqa: F403
import threading
import time

class MidiHandler:
    def __init__(self, note_on_callback=None, note_off_callback=None):
        self.note_on_callback = note_on_callback
        self.note_off_callback = note_off_callback
        self.port = None
        self.listening = False
        self.thread = None

        try:
            port_names = mido.get_input_names()
            logging.info(f"Available MIDI ports: {port_names}")
            if port_names:
                for name in port_names:
                    if "through" not in name.lower():
                        self.port = mido.open_input(name)
                        logging.info(f"Opened MIDI port: {name}")
                        break
                if self.port is None:
                    self.port = mido.open_input(port_names[0])
                    logging.info(f"Opened MIDI port: {port_names[0]}")
            else:
                logging.error("No MIDI ports found.")
        except Exception as e:
            logging.error(f"Error initializing MIDI: {e}")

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
            logging.info("MIDI listener started.")

    def stop_listening(self):
        self.listening = False
        if self.thread:
            self.thread.join()
        logging.info("MIDI listener stopped.")

    def close_port(self):
        if self.port:
            self.port.close()
            logging.info("MIDI port closed.")
