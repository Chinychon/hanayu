# audio/utils.py
import numpy as np
import numba

def midi_to_freq(note, tuning=440.0):
    return tuning * (2 ** ((note - 69) / 12.0))

@numba.njit(cache=True)
def soft_clip(x, a=0.5):
    x = x / (1 + a * np.abs(x)); x = x - 0.01 * x**3
    return x

@numba.njit(cache=True)
def sine_wave(phase, freq, sample_rate):
    sample = np.sin(2 * np.pi * phase)
    phase = (phase + freq / sample_rate) % 1.0
    return sample, phase

@numba.njit(cache=True)
def lfo_process_jit(frames, lfo_phase, lfo_rate, sample_rate, lfo_waveform_idx):
    output = np.zeros(frames, dtype=np.float32)
    phase = lfo_phase
    increment = lfo_rate / sample_rate
    for i in range(frames):
        if lfo_waveform_idx == 0: output[i] = np.sin(2 * np.pi * phase)
        elif lfo_waveform_idx == 1: output[i] = 2 * (phase - np.floor(phase + 0.5))
        elif lfo_waveform_idx == 2: output[i] = np.sign(np.sin(2 * np.pi * phase))
        else: output[i] = 2 * np.abs(2 * (phase - np.floor(phase + 0.5))) - 1
        phase = (phase + increment) % 1.0
    return output, phase

@numba.njit(cache=True)
def oscillator_process_2d_jit(output_buffer, frames, wavetable, phases, frequencies, table_size, sample_rate, pans, gain, add, num_unison_voices, morph_x, morph_y):
    x_steps, y_steps, _ = wavetable.shape
    for n in range(frames):
        x_pos, y_pos = morph_x[n] * (x_steps - 1), morph_y[n] * (y_steps - 1)
        x0, y0 = int(x_pos), int(y_pos)
        x1, y1 = min(x0 + 1, x_steps - 1), min(y0 + 1, y_steps - 1)
        x_frac, y_frac = x_pos - x0, y_pos - y0
        wt00, wt10, wt01, wt11 = wavetable[x0, y0], wavetable[x1, y0], wavetable[x0, y1], wavetable[x1, y1]
        left, right = 0.0, 0.0
        for v in range(num_unison_voices):
            phase, freq, pan = phases[v], frequencies[v], pans[v]
            phase = (phase + freq * table_size / sample_rate) % table_size
            i0, i1 = int(phase), (int(phase) + 1) % table_size
            phase_frac = phase - i0
            s00, s10, s01, s11 = wt00[i0] + (wt00[i1] - wt00[i0]) * phase_frac, wt10[i0] + (wt10[i1] - wt10[i0]) * phase_frac, wt01[i0] + (wt01[i1] - wt01[i0]) * phase_frac, wt11[i0] + (wt11[i1] - wt11[i0]) * phase_frac
            interp_x0, interp_x1 = (1 - x_frac) * s00 + x_frac * s10, (1 - x_frac) * s01 + x_frac * s11
            sample = (1 - y_frac) * interp_x0 + y_frac * interp_x1
            left += sample * np.cos(pan * 1.5707963); right += sample * np.sin(pan * 1.5707963)
            phases[v] = phase
        if add: output_buffer[n, 0] += left * gain; output_buffer[n, 1] += right * gain
        else: output_buffer[n, 0] = left * gain; output_buffer[n, 1] = right * gain
    return phases

@numba.njit(cache=True)
def oscillator_process_1d_jit(output_buffer, frames, wavetable, phases, frequencies, table_size, sample_rate, pans, gain, add, num_unison_voices, wave_a_idx, wave_b_idx, morph, am_mod, fm_mod):
    wave_a, wave_b = wavetable[wave_a_idx], wavetable[wave_b_idx]
    for n in range(frames):
        left, right = 0.0, 0.0
        for v in range(num_unison_voices):
            phase, freq, pan = phases[v], frequencies[v], pans[v]
            fm = freq * (1.0 + fm_mod[n] * 10.0)
            phase = (phase + fm * table_size / sample_rate) % table_size
            i0, i1 = int(phase), (int(phase) + 1) % table_size
            phase_frac = phase - i0
            sample_a, sample_b = wave_a[i0] + (wave_a[i1] - wave_a[i0]) * phase_frac, wave_b[i0] + (wave_b[i1] - wave_b[i0]) * phase_frac
            sample = (1.0 - morph[n]) * sample_a + morph[n] * sample_b
            sample *= (1.0 + am_mod[n] * 2.0)
            left += sample * np.cos(pan * 1.5707963); right += sample * np.sin(pan * 1.5707963)
            phases[v] = phase
        if add: output_buffer[n, 0] += left * gain; output_buffer[n, 1] += right * gain
        else: output_buffer[n, 0] = left * gain; output_buffer[n, 1] = right * gain
    return phases

@numba.njit(cache=True)
def adsr_process(frames, state_int, level, counter, attack_samples, decay_samples, release_samples, attack_start_level, release_start_level, sustain_level, curve):
    output = np.zeros(frames, dtype=np.float32)
    power = 10.0 ** ((curve - 0.5) * 2.0)
    for i in range(frames):
        if state_int == 0:
            if counter >= attack_samples: level, state_int, counter = 1.0, 1, 0
            else: level = attack_start_level + (1.0 - attack_start_level) * ((counter / attack_samples) ** power); counter += 1
        elif state_int == 1:
            if counter >= decay_samples: level, state_int = sustain_level, 2
            else: level = 1.0 - (1.0 - sustain_level) * ((counter / decay_samples) ** power); counter += 1
        elif state_int == 2: level = sustain_level
        elif state_int == 3:
            if counter >= release_samples: level, state_int = 0.0, 4
            else: level = release_start_level * ((1.0 - counter / release_samples) ** power); counter += 1
        else: level = 0.0
        output[i] = level
    return output, state_int, level, counter

@numba.njit(cache=True)
def svf_process(buffer, z1, z2, g_prev, R_prev, g_target, R_target, filter_type_int, cutoff_lfo):
    frames, channels = buffer.shape
    out = np.zeros_like(buffer)
    g_inc = (g_target - g_prev) / frames
    R_inc = (R_target - R_prev) / frames

    for c in range(channels):
        x = buffer[:, c]
        v1, v2 = z1[c], z2[c]
        g = g_prev
        R = R_prev

        for n in range(frames):
            if abs(v1) < 1e-20: v1 = 0.0
            if abs(v2) < 1e-20: v2 = 0.0

            g_mod = g * (1.0 + cutoff_lfo[n])
            h = (x[n] - (2.0*R)*v1 - v2) / (1.0 + g_mod*(g_mod + 2.0*R))
            v1_new = v1 + g_mod*h
            v2_new = v2 + g_mod*v1_new

            v1 = v1_new
            v2 = v2_new

            if filter_type_int == 0:      # LP
                out[n, c] = v2
            elif filter_type_int == 1:    # HP
                out[n, c] = h
            else:                         # BP
                out[n, c] = v1

            g += g_inc
            R += R_inc

        z1[c], z2[c] = v1, v2

    return out, z1, z2, g, R

@numba.njit(cache=True)
def poly_voice_process_jit(
    output_buffer, frames, active_indices, gain_compensation,
    osc1_wavetable, osc2_wavetable, sample_rate,
    osc1_params, osc2_params, lfo_filter_params, lfo_osc1_x_params, lfo_osc1_y_params, adsr_params, morph_adsr_params, filter_params,
    voice_active_mask, voice_notes, voice_ages, voice_velocities,
    osc1_phases, osc1_freqs, osc1_pans, osc1_num_unison,
    osc2_phases, osc2_freqs, osc2_pans, osc2_num_unison,
    sub_osc_phases,
    env_state, morph_env_state, filter_state
):
    osc1_enabled, osc1_gain, osc1_morph_x, osc1_morph_y, sub_osc_enabled, sub_osc_gain = osc1_params
    osc2_enabled, osc2_gain, osc2_wave_a_idx, osc2_wave_b_idx, osc2_am, osc2_fm, osc2_morph = osc2_params
    lfo_filter_enabled, lfo_filter_waveform_idx, lfo_filter_phase, lfo_filter_rate, lfo_filter_mod_amount = lfo_filter_params
    lfo_osc1_x_enabled, lfo_osc1_x_waveform_idx, lfo_osc1_x_phase, lfo_osc1_x_rate, lfo_osc1_x_mod_amount = lfo_osc1_x_params
    lfo_osc1_y_enabled, lfo_osc1_y_waveform_idx, lfo_osc1_y_phase, lfo_osc1_y_rate, lfo_osc1_y_mod_amount = lfo_osc1_y_params
    adsr_attack_s, adsr_decay_s, adsr_sustain, adsr_release_s, adsr_curve = adsr_params
    morph_adsr_enabled, morph_adsr_attack_s, morph_adsr_decay_s, morph_adsr_sustain, morph_adsr_release_s, morph_adsr_curve = morph_adsr_params
    filter_enabled, filter_target_g, filter_target_k, filter_type = filter_params
    
    attack_samples, decay_samples, release_samples = max(3, int(adsr_attack_s * sample_rate)), max(1, int(adsr_decay_s * sample_rate)), max(1, int(adsr_release_s * sample_rate))
    morph_attack_samples, morph_decay_samples, morph_release_samples = max(3, int(morph_adsr_attack_s * sample_rate)), max(1, int(morph_adsr_decay_s * sample_rate)), max(1, int(morph_adsr_release_s * sample_rate))
    smoothing_alpha = 0.05
    table_size_1, table_size_2 = osc1_wavetable.shape[2], osc2_wavetable.shape[1]
    
    if lfo_filter_enabled:
        lfo_filter_signal, new_lfo_filter_phase = lfo_process_jit(frames, lfo_filter_phase, lfo_filter_rate, sample_rate, lfo_filter_waveform_idx)
    else:
        lfo_filter_signal, new_lfo_filter_phase = np.zeros(frames, dtype=np.float32), lfo_filter_phase

    if lfo_osc1_x_enabled:
        lfo_osc1_x_signal, new_lfo_osc1_x_phase = lfo_process_jit(frames, lfo_osc1_x_phase, lfo_osc1_x_rate, sample_rate, lfo_osc1_x_waveform_idx)
    else:
        lfo_osc1_x_signal, new_lfo_osc1_x_phase = np.zeros(frames, dtype=np.float32), lfo_osc1_x_phase

    if lfo_osc1_y_enabled:
        lfo_osc1_y_signal, new_lfo_osc1_y_phase = lfo_process_jit(frames, lfo_osc1_y_phase, lfo_osc1_y_rate, sample_rate, lfo_osc1_y_waveform_idx)
    else:
        lfo_osc1_y_signal, new_lfo_osc1_y_phase = np.zeros(frames, dtype=np.float32), lfo_osc1_y_phase

    osc1_morph_x_mod = osc1_morph_x + lfo_osc1_x_signal * lfo_osc1_x_mod_amount
    osc1_morph_y_mod = osc1_morph_y + lfo_osc1_y_signal * lfo_osc1_y_mod_amount

    for v_idx in active_indices:
        voice_buffer = np.zeros((frames, 2), dtype=np.float32)
        osc1_output_dry = np.zeros((frames, 2), dtype=np.float32)
        
        if osc1_enabled:
            dry_phases = np.copy(osc1_phases[v_idx])
            oscillator_process_2d_jit(osc1_output_dry, frames, osc1_wavetable, dry_phases, osc1_freqs[v_idx], table_size_1, sample_rate, osc1_pans[v_idx], osc1_gain, False, osc1_num_unison[v_idx], np.full(frames, osc1_morph_x), np.full(frames, osc1_morph_y))
            
            osc1_phases[v_idx] = oscillator_process_2d_jit(voice_buffer, frames, osc1_wavetable, osc1_phases[v_idx], osc1_freqs[v_idx], table_size_1, sample_rate, osc1_pans[v_idx], osc1_gain, False, osc1_num_unison[v_idx], np.clip(osc1_morph_x_mod, 0, 1), np.clip(osc1_morph_y_mod, 0, 1))

        if sub_osc_enabled:
            sub_phase = sub_osc_phases[v_idx]
            sub_freq = osc1_freqs[v_idx][0] * 0.5
            for n in range(frames):
                sample, sub_phase = sine_wave(sub_phase, sub_freq, sample_rate)
                voice_buffer[n, 0] += sample * sub_osc_gain
                voice_buffer[n, 1] += sample * sub_osc_gain
            sub_osc_phases[v_idx] = sub_phase

        if morph_adsr_enabled:
            morph_env_output, state, level, counter = adsr_process(frames, morph_env_state[v_idx, 0], morph_env_state[v_idx, 1], morph_env_state[v_idx, 2], morph_attack_samples, morph_decay_samples, morph_release_samples, morph_env_state[v_idx, 3], morph_env_state[v_idx, 4], morph_adsr_sustain, morph_adsr_curve)
            morph_env_state[v_idx, 0], morph_env_state[v_idx, 1], morph_env_state[v_idx, 2] = state, level, counter
            morph_env = morph_env_output * np.float32(osc2_morph)
        else:
            morph_env = np.full(frames, osc2_morph, dtype=np.float32)

        if osc2_enabled:
            mod_signal = (osc1_output_dry[:, 0] + osc1_output_dry[:, 1]) * 0.5
            osc2_phases[v_idx] = oscillator_process_1d_jit(voice_buffer, frames, osc2_wavetable, osc2_phases[v_idx], osc2_freqs[v_idx], table_size_2, sample_rate, osc2_pans[v_idx], osc2_gain, True, osc2_num_unison[v_idx], osc2_wave_a_idx, osc2_wave_b_idx, morph_env, mod_signal * osc2_am, mod_signal * osc2_fm)
        
        if filter_enabled:
            g_target, R_target = filter_params[1], filter_params[2]
            z1, z2 = filter_state[v_idx, 0:2], filter_state[v_idx, 2:4]
            g_prev, R_prev = filter_state[v_idx, 4], filter_state[v_idx, 5]
            lfo_signal = lfo_filter_signal * lfo_filter_mod_amount
            filtered_signal, new_z1, new_z2, new_g, new_R = svf_process(voice_buffer, z1, z2, g_prev, R_prev, g_target, R_target, filter_type, lfo_signal)
            filter_state[v_idx, 0:2], filter_state[v_idx, 2:4] = new_z1, new_z2
            filter_state[v_idx, 4], filter_state[v_idx, 5] = new_g, new_R
        else: filtered_signal = voice_buffer

        amp_env, state, level, counter = adsr_process(frames, env_state[v_idx, 0], env_state[v_idx, 1], env_state[v_idx, 2], attack_samples, decay_samples, release_samples, env_state[v_idx, 3], env_state[v_idx, 4], adsr_sustain, adsr_curve)
        env_state[v_idx, 0], env_state[v_idx, 1], env_state[v_idx, 2] = state, level, counter
        if state == 4: voice_active_mask[v_idx] = False
        output_buffer += filtered_signal * amp_env.reshape(-1, 1) * voice_velocities[v_idx] * gain_compensation

    return new_lfo_filter_phase, new_lfo_osc1_x_phase, new_lfo_osc1_y_phase, osc1_phases, osc2_phases, sub_osc_phases, env_state, morph_env_state, filter_state, voice_active_mask
