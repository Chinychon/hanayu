# audio/wavetables.py
import numpy as np
from numba import njit
from constants import TABLE_SIZE

# --- 1D Waveform Generation ---

@njit(cache=True)
def generate_sine():
    t = np.arange(TABLE_SIZE, dtype=np.float32) * (2 * np.pi / TABLE_SIZE)
    return np.sin(t)

@njit(cache=True)
def generate_saw():
    t = np.arange(TABLE_SIZE, dtype=np.float32) * (2 / TABLE_SIZE)
    return 2 * (t - np.floor(t + 0.5))

@njit(cache=True)
def generate_square():
    t = np.arange(TABLE_SIZE, dtype=np.float32) * (2 * np.pi / TABLE_SIZE)
    return np.sign(np.sin(t))

@njit(cache=True)
def generate_triangle():
    t = np.arange(TABLE_SIZE, dtype=np.float32) * (2 / TABLE_SIZE)
    val = 2 * np.abs(2 * (t - np.floor(t + 0.5))) - 1
    return val

@njit(cache=True)
def generate_additive():
    t = np.arange(TABLE_SIZE, dtype=np.float32) * (2 * np.pi / TABLE_SIZE)
    wt = np.zeros(TABLE_SIZE, dtype=np.float32)
    for h in range(1, 12):
        wt += np.sin(h * t) / h
    return wt

@njit(cache=True)
def generate_pulse():
    t = np.arange(TABLE_SIZE, dtype=np.float32) * (2 * np.pi / TABLE_SIZE)
    return np.sign(np.sin(t) - 0.8)  # Approximate pulse wave

@njit(cache=True)
def generate_harmonics():
    """ A waveform with a rich, bright harmonic series """
    t = np.arange(TABLE_SIZE, dtype=np.float32) * (2 * np.pi / TABLE_SIZE)
    wt = np.zeros(TABLE_SIZE, dtype=np.float32)
    harmonics = np.array([1, 2, 3, 5, 8], dtype=np.int32)  # Fibonacci harmonics
    for h in harmonics:
        wt += np.sin(h * t) / h
    return wt

def generate_noise():
    """ Periodically repeating white noise """
    noise = np.random.uniform(-1, 1, TABLE_SIZE)
    # Fade in/out to avoid clicks
    window = np.hanning(TABLE_SIZE)
    return noise * window

# --- 2D Wavetable Generation ---

@njit(cache=True)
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