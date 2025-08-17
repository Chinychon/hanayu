# audio/wavetables.py
import numpy as np
from scipy.signal import sawtooth, square

TABLE_SIZE = 2048

# --- 1D Waveform Generation ---

def generate_sine():
    return np.sin(np.linspace(0, 2 * np.pi, TABLE_SIZE, endpoint=False))

def generate_saw():
    return sawtooth(np.linspace(0, 2 * np.pi, TABLE_SIZE, endpoint=False))

def generate_square():
    return square(np.linspace(0, 2 * np.pi, TABLE_SIZE, endpoint=False))

def generate_triangle():
    return sawtooth(np.linspace(0, 2 * np.pi, TABLE_SIZE, endpoint=False), 0.5)

def generate_additive():
    t = np.linspace(0, 2 * np.pi, TABLE_SIZE, endpoint=False)
    wt = np.zeros(TABLE_SIZE, dtype=np.float32)
    for h in range(1, 12):
        wt += np.sin(h * t) / h
    return wt

def generate_pulse():
    return square(np.linspace(0, 2 * np.pi, TABLE_SIZE, endpoint=False), duty=0.2)

def generate_harmonics():
    """ A waveform with a rich, bright harmonic series """
    t = np.linspace(0, 2 * np.pi, TABLE_SIZE, endpoint=False)
    wt = np.zeros(TABLE_SIZE, dtype=np.float32)
    for h in [1, 2, 3, 5, 8]: # Fibonacci harmonics
        wt += np.sin(h * t) / h
    return wt

def generate_noise():
    """ Periodically repeating white noise """
    noise = np.random.uniform(-1, 1, TABLE_SIZE)
    # Fade in/out to avoid clicks
    window = np.hanning(TABLE_SIZE)
    return noise * window

# --- 2D Wavetable Generation ---

def generate_2d_wavetable(x_steps=16, y_steps=16):
    """
    Generates a 2D wavetable using bilinear interpolation.
    Corners:
      Top-Left (0,1): Square
      Top-Right (1,1): Saw
      Bottom-Left (0,0): Sine
      Bottom-Right (1,0): Triangle
    """
    wavetable_2d = np.zeros((x_steps, y_steps, TABLE_SIZE), dtype=np.float32)

    # Define the four corner waveforms
    q00 = generate_sine()     # Bottom-Left (x=0, y=0)
    q10 = generate_triangle() # Bottom-Right (x=1, y=0)
    q01 = generate_square()   # Top-Left (x=0, y=1)
    q11 = generate_saw()      # Top-Right (x=1, y=1)

    for i in range(x_steps):
        x = i / (x_steps - 1)
        for j in range(y_steps):
            y = j / (y_steps - 1)
            
            # Bilinear interpolation
            r1 = (1 - x) * q00 + x * q10
            r2 = (1 - x) * q01 + x * q11
            final_wave = (1 - y) * r1 + y * r2
            
            wavetable_2d[i, j, :] = final_wave

    return wavetable_2d


class WavetableStore:
    def __init__(self):
        # 2D Wavetable for Oscillator 1
        self.wavetable_2d = generate_2d_wavetable()

        # 1D Wavetables for Oscillator 2
        self.wavetables_1d = {
            "Sine": generate_sine(),
            "Square": generate_square(),
            "Triangle": generate_triangle(),
            "Saw": generate_saw(),
            "Additive": generate_additive(),
            "Pulse": generate_pulse(),
            "Harmonics": generate_harmonics(),
            "Noise": generate_noise(),
            "Custom": generate_sine(), # Placeholder for user-defined waveform
        }

        # Normalize all wavetables
        self.normalize_wavetables()

        # For efficient lookup in the JIT code, we need a contiguous numpy array
        # and a list to map indices to names.
        self.wavetable_1d_names = list(self.wavetables_1d.keys())
        self.wavetable_1d_names_osc2 = ["Harmonics", "Pulse", "Additive", "Noise", "Custom"]
        self.wavetable_1d_array = np.array(list(self.wavetables_1d.values()), dtype=np.float32)

    def normalize_wavetables(self):
        # Normalize 2D wavetable
        max_abs_2d = np.max(np.abs(self.wavetable_2d))
        if max_abs_2d > 1e-6:
            self.wavetable_2d /= max_abs_2d

        # Normalize 1D wavetables
        for name, wt in self.wavetables_1d.items():
            max_abs_1d = np.max(np.abs(wt))
            if max_abs_1d > 1e-6:
                self.wavetables_1d[name] = wt / max_abs_1d


# --- Global Wavetable Instance ---
wavetable_store = WavetableStore()