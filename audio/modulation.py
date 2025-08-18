# audio/modulation.py
import numpy as np
from numba import njit
from constants import MIN_ATTACK_SAMPLES, MIN_DECAY_RELEASE_SAMPLES

@njit(cache=True)
def lfo_process(phases, rates, shape, sample_rate, table_size=2048):
    """
    Generates LFO output for a block of samples.
    'shape' determines the waveform: 0=Sine, 1=Triangle.
    """
    output = np.zeros_like(phases)
    for i in range(len(phases)):
        phase = phases[i]
        rate = rates[i]
        
        if shape == 0: # Sine
            output[i] = np.sin(phase * 2 * np.pi / table_size)
        elif shape == 1: # Triangle
            val = (phase / table_size) * 4.0
            if val > 2.0:
                val = 4.0 - val
            output[i] = val - 1.0

        phases[i] = (phase + rate * table_size / sample_rate) % table_size
        
    return output, phases

@njit(cache=True)
def lfo_process_vectorized(frames, start_phase, rate, shape, sample_rate, table_size=2048):
    output = np.zeros(frames, dtype=np.float32)
    phase = start_phase
    phase_increment = rate * table_size / sample_rate
    for i in range(frames):
        if shape == 0: # Sine
            output[i] = np.sin(phase * 2 * np.pi / table_size)
        elif shape == 1: # Triangle
            val = (phase / table_size) * 4.0
            if val > 2.0:
                val = 4.0 - val
            output[i] = val - 1.0
        phase = (phase + phase_increment) % table_size
    return output, phase

@njit(cache=True)
def mod_adsr_process(frames, state_int, level, counter, attack_samples, decay_samples, 
                     release_samples, sustain_level, curve):
    """
    A dedicated ADSR process for modulation, simplified from the main envelope.
    It does not handle starting from a non-zero level.
    """
    output = np.zeros(frames, dtype=np.float32)
    power = 10.0 ** ((curve - 0.5) * 2.0)

    for i in range(frames):
        if state_int == 0: # attack
            if counter >= attack_samples:
                level = 1.0
                state_int = 1 # decay
                counter = 0
            else:
                progress = counter / attack_samples
                level = progress ** power
                counter += 1
        
        elif state_int == 1: # decay
            if counter >= decay_samples:
                level = sustain_level
                state_int = 2 # sustain
            else:
                progress = counter / decay_samples
                level = 1.0 - (1.0 - sustain_level) * (progress ** power)
                counter += 1

        elif state_int == 2: # sustain
            level = sustain_level

        elif state_int == 3: # release
            if counter >= release_samples:
                level = 0.0
                state_int = 4 # idle
            else:
                progress = counter / release_samples
                # Simple linear release for modulation
                level = sustain_level * (1.0 - progress)
                counter += 1
        
        else: # idle
            level = 0.0
        
        output[i] = level
        
    return output, state_int, level, counter
