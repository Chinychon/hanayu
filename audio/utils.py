# audio/utils.py
import numpy as np
import numba

def midi_to_freq(note, tuning=440.0):
    """Converts a MIDI note number to a frequency."""
    return tuning * (2 ** ((note - 69) / 12.0))

@numba.njit(cache=True)
def soft_clip(x, a=0.5):
    """A multi-stage soft clipper for a more analog character."""
    x = x / (1 + a * np.abs(x))
    x = x - 0.01 * x**3
    return x

@numba.njit(cache=True)
def oscillator_process_2d_jit(output_buffer, frames, wavetable,
                              phases, frequencies, table_size, sample_rate,
                              pans, gain, add, num_unison_voices,
                              morph_x, morph_y):
    x_steps, y_steps, _ = wavetable.shape
    
    # Calculate indices and fractions for bilinear interpolation
    x_pos = morph_x * (x_steps - 1)
    y_pos = morph_y * (y_steps - 1)
    x0 = int(x_pos)
    y0 = int(y_pos)
    x1 = min(x0 + 1, x_steps - 1)
    y1 = min(y0 + 1, y_steps - 1)
    x_frac = x_pos - x0
    y_frac = y_pos - y0

    # Get the four corner wavetables
    wt00 = wavetable[x0, y0]
    wt10 = wavetable[x1, y0]
    wt01 = wavetable[x0, y1]
    wt11 = wavetable[x1, y1]

    for n in range(frames):
        left = 0.0
        right = 0.0
        for v in range(num_unison_voices):
            phase = phases[v]
            freq = frequencies[v]
            pan = pans[v]

            phase += freq * table_size / sample_rate
            phase %= table_size

            i0 = int(phase)
            i1 = (i0 + 1) % table_size
            phase_frac = phase - i0

            # Interpolate within each of the four wavetables
            s00 = wt00[i0] + (wt00[i1] - wt00[i0]) * phase_frac
            s10 = wt10[i0] + (wt10[i1] - wt10[i0]) * phase_frac
            s01 = wt01[i0] + (wt01[i1] - wt01[i0]) * phase_frac
            s11 = wt11[i0] + (wt11[i1] - wt11[i0]) * phase_frac

            # Bilinear interpolation between the four samples
            interp_x0 = (1 - x_frac) * s00 + x_frac * s10
            interp_x1 = (1 - x_frac) * s01 + x_frac * s11
            sample = (1 - y_frac) * interp_x0 + y_frac * interp_x1

            left += sample * np.cos(pan * 1.5707963)
            right += sample * np.sin(pan * 1.5707963)
            phases[v] = phase

        if add:
            output_buffer[n, 0] += left * gain
            output_buffer[n, 1] += right * gain
        else:
            output_buffer[n, 0] = left * gain
            output_buffer[n, 1] = right * gain
    return phases

@numba.njit(cache=True)
def oscillator_process_1d_jit(output_buffer, frames, wavetable,
                              phases, frequencies, table_size, sample_rate,
                              pans, gain, add, num_unison_voices,
                              wave_a_idx, wave_b_idx, morph):
    wave_a = wavetable[wave_a_idx]
    wave_b = wavetable[wave_b_idx]

    for n in range(frames):
        left = 0.0
        right = 0.0
        for v in range(num_unison_voices):
            phase = phases[v]
            freq = frequencies[v]
            pan = pans[v]

            phase += freq * table_size / sample_rate
            phase %= table_size

            i0 = int(phase)
            i1 = (i0 + 1) % table_size
            
            frac = phase - i0
            sample_a = wave_a[i0] + (wave_a[i1] - wave_a[i0]) * frac
            sample_b = wave_b[i0] + (wave_b[i1] - wave_b[i0]) * frac
            sample = (1.0 - morph) * sample_a + morph * sample_b

            left += sample * np.cos(pan * 1.5707963)
            right += sample * np.sin(pan * 1.5707963)
            phases[v] = phase

        if add:
            output_buffer[n, 0] += left * gain
            output_buffer[n, 1] += right * gain
        else:
            output_buffer[n, 0] = left * gain
            output_buffer[n, 1] = right * gain
    return phases

@numba.njit(cache=True)
def oscillator_process_1d_mod_jit(output_buffer, frames, wavetable,
                                  phases, frequencies, table_size, sample_rate,
                                  pans, gain, add, num_unison_voices,
                                  wave_a_idx, wave_b_idx, morph,
                                  mod_buffer, mod_amount, mod_type):
    wave_a = wavetable[wave_a_idx]
    wave_b = wavetable[wave_b_idx]

    for n in range(frames):
        left = 0.0
        right = 0.0
        mod_signal = (mod_buffer[n, 0] + mod_buffer[n, 1]) * 0.5 # Mono mod signal
        
        for v in range(num_unison_voices):
            phase = phases[v]
            freq = frequencies[v]
            pan = pans[v]

            if mod_type == 1: # FM
                fm_freq = freq * (1.0 + mod_signal * mod_amount * 5.0)
                phase += fm_freq * table_size / sample_rate
            else:
                phase += freq * table_size / sample_rate
            
            phase %= table_size

            i0 = int(phase)
            i1 = (i0 + 1) % table_size
            
            frac = phase - i0
            sample_a = wave_a[i0] + (wave_a[i1] - wave_a[i0]) * frac
            sample_b = wave_b[i0] + (wave_b[i1] - wave_b[i0]) * frac
            sample = (1.0 - morph) * sample_a + morph * sample_b

            if mod_type == 2: # AM
                sample *= (1.0 + mod_signal * mod_amount)

            left += sample * np.cos(pan * 1.5707963)
            right += sample * np.sin(pan * 1.5707963)
            phases[v] = phase

        if add:
            output_buffer[n, 0] += left * gain
            output_buffer[n, 1] += right * gain
        else:
            output_buffer[n, 0] = left * gain
            output_buffer[n, 1] = right * gain
    return phases


@numba.njit(cache=True)
def adsr_process(frames, state_int, level, counter, attack_samples, decay_samples, release_samples, 
                 attack_start_level, release_start_level, sustain_level, curve):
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
                level = attack_start_level + (1.0 - attack_start_level) * (progress ** power)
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
                level = release_start_level * ((1.0 - progress) ** power)
                counter += 1
        
        else: # idle
            level = 0.0
        
        output[i] = level
        
    return output, state_int, level, counter

@numba.njit(cache=True)
def svf_process(buffer, z1, z2, g, k, filter_type_int):
    frames, channels = buffer.shape
    out = np.zeros_like(buffer)
    for c in range(channels):
        x = buffer[:, c]
        z1c, z2c = z1[c], z2[c]
        for n in range(frames):
            hp = x[n] - z2c - k * z1c
            bp = np.tanh(g * hp + z1c)
            lp = np.tanh(g * bp + z2c)
            z1c, z2c = bp, lp

            if filter_type_int == 0:
                out[n, c] = lp
            elif filter_type_int == 1:
                out[n, c] = hp
            else:
                out[n, c] = bp
        z1[c], z2[c] = z1c, z2c
    return out, z1, z2

@numba.njit(cache=True)
def poly_voice_process_jit(
    output_buffer, frames, active_indices, gain_compensation,
    # Global Synth State
    osc1_wavetable, osc2_wavetable, sample_rate,
    osc1_enabled, osc1_gain, osc1_morph_x, osc1_morph_y,
    osc2_enabled, osc2_gain, osc2_wave_a_idx, osc2_wave_b_idx, osc2_morph,
    osc1_mod_target, osc1_mod_amount, # 0=None, 1=FM, 2=AM
    adsr_attack_s, adsr_decay_s, adsr_sustain_level, adsr_release_s, adsr_curve,
    filter_enabled, filter_target_g, filter_target_k, filter_type,
    # Per-Voice State
    voice_active_mask, voice_notes, voice_ages, voice_velocities,
    osc1_phases, osc1_freqs, osc1_pans, osc1_num_unison,
    osc2_phases, osc2_freqs, osc2_pans, osc2_num_unison,
    env_state_int, env_level, env_counter, env_attack_start_level, env_release_start_level,
    filter_z1, filter_z2, filter_g, filter_k
):
    attack_samples = max(3, int(adsr_attack_s * sample_rate))
    decay_samples = max(1, int(adsr_decay_s * sample_rate))
    release_samples = max(1, int(adsr_release_s * sample_rate))
    smoothing_alpha = 0.05
    table_size_1 = osc1_wavetable.shape[2]
    table_size_2 = osc2_wavetable.shape[1]

    for v_idx in active_indices:
        voice_buffer = np.zeros((frames, 2), dtype=np.float32)
        osc1_output = np.zeros((frames, 2), dtype=np.float32)
        
        if osc1_enabled:
            osc1_phases[v_idx] = oscillator_process_2d_jit(
                osc1_output, frames, osc1_wavetable,
                osc1_phases[v_idx], osc1_freqs[v_idx], table_size_1, sample_rate,
                osc1_pans[v_idx], osc1_gain, add=False, num_unison_voices=osc1_num_unison[v_idx],
                morph_x=osc1_morph_x, morph_y=osc1_morph_y
            )

        if osc1_mod_target == 0: # No modulation
            voice_buffer += osc1_output
        
        if osc2_enabled:
            if osc1_mod_target > 0 and osc1_enabled:
                osc2_phases[v_idx] = oscillator_process_1d_mod_jit(
                    voice_buffer, frames, osc2_wavetable,
                    osc2_phases[v_idx], osc2_freqs[v_idx], table_size_2, sample_rate,
                    osc2_pans[v_idx], osc2_gain, add=True, num_unison_voices=osc2_num_unison[v_idx],
                    wave_a_idx=osc2_wave_a_idx, wave_b_idx=osc2_wave_b_idx, morph=osc2_morph,
                    mod_buffer=osc1_output, mod_amount=osc1_mod_amount, mod_type=osc1_mod_target
                )
            else:
                osc2_phases[v_idx] = oscillator_process_1d_jit(
                    voice_buffer, frames, osc2_wavetable,
                    osc2_phases[v_idx], osc2_freqs[v_idx], table_size_2, sample_rate,
                    osc2_pans[v_idx], osc2_gain, add=True, num_unison_voices=osc2_num_unison[v_idx],
                    wave_a_idx=osc2_wave_a_idx, wave_b_idx=osc2_wave_b_idx, morph=osc2_morph
                )

        if filter_enabled:
            g, k = filter_g[v_idx], filter_k[v_idx]
            diff_g, diff_k = filter_target_g - g, filter_target_k - k
            g += smoothing_alpha * diff_g
            k += smoothing_alpha * diff_k
            filter_g[v_idx], filter_k[v_idx] = g, k
            
            filtered_signal, z1, z2 = svf_process(
                voice_buffer, filter_z1[v_idx], filter_z2[v_idx], g, k, filter_type
            )
            filter_z1[v_idx], filter_z2[v_idx] = z1, z2
        else:
            filtered_signal = voice_buffer

        env, state_int, level, counter = adsr_process(
            frames, env_state_int[v_idx], env_level[v_idx], env_counter[v_idx],
            attack_samples, decay_samples, release_samples,
            env_attack_start_level[v_idx], env_release_start_level[v_idx],
            adsr_sustain_level, adsr_curve
        )
        env_state_int[v_idx], env_level[v_idx], env_counter[v_idx] = state_int, level, counter
        
        if state_int == 4: voice_active_mask[v_idx] = False

        output_buffer += filtered_signal * env.reshape(-1, 1) * voice_velocities[v_idx] * gain_compensation

    return (
        osc1_phases, osc2_phases,
        env_state_int, env_level, env_counter,
        filter_z1, filter_z2, filter_g, filter_k,
        voice_active_mask
    )