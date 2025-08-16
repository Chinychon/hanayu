# audio/utils.py
import numpy as np

def midi_to_freq(note, tuning=440.0):
    """Converts a MIDI note number to a frequency."""
    return tuning * (2 ** ((note - 69) / 12.0))

def soft_clip(x, a=0.5):
    """Cheaper soft clipping function than np.tanh."""
    return x / (1 + a * np.abs(x))
