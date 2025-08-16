# audio/utils.py
import numpy as np
import numba

def midi_to_freq(note, tuning=440.0):
    """Converts a MIDI note number to a frequency."""
    return tuning * (2 ** ((note - 69) / 12.0))

def soft_clip(x, a=0.5):
    """Cheaper soft clipping function than np.tanh."""
    return x / (1 + a * np.abs(x))

@numba.njit
def oscillator_process_jit(output_buffer, frames, wavetable, waveform_index,
                           phases, frequencies, table_size, sample_rate,
                           pans, gain, add):
    num_voices = len(frequencies)
    waveform = wavetable[waveform_index]

    for n in range(frames):
        left = 0.0
        right = 0.0
        for v in range(num_voices):
            phase = phases[v]
            freq = frequencies[v]
            pan = pans[v]

            # Increment phase
            phase += freq * table_size / sample_rate
            if phase >= table_size:
                phase -= table_size

            i0 = int(phase)
            i1 = (i0 + 1) % table_size
            frac = phase - i0
            sample = waveform[i0] + (waveform[i1] - waveform[i0]) * frac

            # Stereo panning
            left += sample * np.cos(pan * 1.5707963)  # pi/2
            right += sample * np.sin(pan * 1.5707963)

            phases[v] = phase

        if add:
            output_buffer[n, 0] += left * gain
            output_buffer[n, 1] += right * gain
        else:
            output_buffer[n, 0] = left * gain
            output_buffer[n, 1] = right * gain

    return phases
