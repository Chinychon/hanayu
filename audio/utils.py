# audio/utils.py
import numpy as np
import numba
from constants import MIN_ATTACK_SAMPLES, MIN_DECAY_RELEASE_SAMPLES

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
    out = np.zeros((frames, channels), dtype=np.float32)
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
    osc1_params, osc2_params, lfo1_params, lfo2_params, lfo3_params, 
    adsr_params, adsr1_params, adsr2_params, filter_params, filter2_params, routing_mode,
    voice_active_mask, voice_notes, voice_ages, voice_velocities,
    osc1_phases, osc1_freqs, osc1_pans, osc1_num_unison,
    osc2_phases, osc2_freqs, osc2_pans, osc2_num_unison,
    sub_osc_phases,
    env_state, adsr1_env_state, adsr2_env_state, filter_state, filter2_state
):
    osc1_enabled, osc1_gain, osc1_morph_x, osc1_morph_y, sub_osc_enabled, sub_osc_gain = osc1_params
    osc2_enabled, osc2_gain, osc2_wave_a_idx, osc2_wave_b_idx, osc2_am, osc2_fm, osc2_morph = osc2_params
    lfo1_enabled, lfo1_waveform_idx, lfo1_phase, lfo1_rate, lfo1_mod_amount, lfo1_amount = lfo1_params
    lfo2_enabled, lfo2_waveform_idx, lfo2_phase, lfo2_rate, lfo2_mod_amount, lfo2_amount = lfo2_params
    lfo3_enabled, lfo3_waveform_idx, lfo3_phase, lfo3_rate, lfo3_mod_amount, lfo3_amount = lfo3_params
    adsr_attack_s, adsr_decay_s, adsr_sustain, adsr_release_s, adsr_curve = adsr_params
    adsr1_enabled, adsr1_attack_s, adsr1_decay_s, adsr1_sustain, adsr1_release_s, adsr1_curve, adsr1_amount = adsr1_params
    adsr2_enabled, adsr2_attack_s, adsr2_decay_s, adsr2_sustain, adsr2_release_s, adsr2_curve, adsr2_amount = adsr2_params
    filter_enabled, filter_target_g, filter_target_k, filter_type = filter_params
    filter2_enabled, filter2_target_g, filter2_target_k, filter2_type = filter2_params
    
    attack_samples, decay_samples, release_samples = max(MIN_ATTACK_SAMPLES, int(adsr_attack_s * sample_rate)), max(MIN_DECAY_RELEASE_SAMPLES, int(adsr_decay_s * sample_rate)), max(MIN_DECAY_RELEASE_SAMPLES, int(adsr_release_s * sample_rate))
    adsr1_attack_samples, adsr1_decay_samples, adsr1_release_samples = max(MIN_ATTACK_SAMPLES, int(adsr1_attack_s * sample_rate)), max(MIN_DECAY_RELEASE_SAMPLES, int(adsr1_decay_s * sample_rate)), max(MIN_DECAY_RELEASE_SAMPLES, int(adsr1_release_s * sample_rate))
    adsr2_attack_samples, adsr2_decay_samples, adsr2_release_samples = max(MIN_ATTACK_SAMPLES, int(adsr2_attack_s * sample_rate)), max(MIN_DECAY_RELEASE_SAMPLES, int(adsr2_decay_s * sample_rate)), max(MIN_DECAY_RELEASE_SAMPLES, int(adsr2_release_s * sample_rate))
    table_size_1, table_size_2 = osc1_wavetable.shape[2], osc2_wavetable.shape[1]
    
    # Process LFOs
    if lfo1_enabled:
        lfo1_signal, new_lfo1_phase = lfo_process_jit(frames, lfo1_phase, lfo1_rate, sample_rate, lfo1_waveform_idx)
    else:
        lfo1_signal, new_lfo1_phase = np.zeros(frames, dtype=np.float32), lfo1_phase

    if lfo2_enabled:
        lfo2_signal, new_lfo2_phase = lfo_process_jit(frames, lfo2_phase, lfo2_rate, sample_rate, lfo2_waveform_idx)
    else:
        lfo2_signal, new_lfo2_phase = np.zeros(frames, dtype=np.float32), lfo2_phase

    if lfo3_enabled:
        lfo3_signal, new_lfo3_phase = lfo_process_jit(frames, lfo3_phase, lfo3_rate, sample_rate, lfo3_waveform_idx)
    else:
        lfo3_signal, new_lfo3_phase = np.zeros(frames, dtype=np.float32), lfo3_phase

    # The modulation matrix is now handled in the audio engine, so we use the modulated parameters directly
    # No more hardcoded mappings - any LFO/ADSR can control any parameter via the matrix

    for v_idx in active_indices:
        voice_buffer = np.zeros((frames, 2), dtype=np.float32)
        osc1_output_dry = np.zeros((frames, 2), dtype=np.float32)
        
        if osc1_enabled:
            dry_phases = np.copy(osc1_phases[v_idx])
            oscillator_process_2d_jit(osc1_output_dry, frames, osc1_wavetable, dry_phases, osc1_freqs[v_idx], table_size_1, sample_rate, osc1_pans[v_idx], osc1_gain, False, osc1_num_unison[v_idx], np.full(frames, osc1_morph_x), np.full(frames, osc1_morph_y))
            
            # Use the modulated parameters directly (modulation handled in audio engine)
            # Manual clamping instead of np.clip for Numba compatibility
            morph_x_clamped = max(0.0, min(1.0, osc1_morph_x))
            morph_y_clamped = max(0.0, min(1.0, osc1_morph_y))
            # Create arrays filled with the modulated values since oscillator expects arrays
            morph_x_array = np.full(frames, morph_x_clamped, dtype=np.float32)
            morph_y_array = np.full(frames, morph_y_clamped, dtype=np.float32)
            osc1_phases[v_idx] = oscillator_process_2d_jit(voice_buffer, frames, osc1_wavetable, osc1_phases[v_idx], osc1_freqs[v_idx], table_size_1, sample_rate, osc1_pans[v_idx], osc1_gain, False, osc1_num_unison[v_idx], morph_x_array, morph_y_array)

        if sub_osc_enabled:
            sub_phase = sub_osc_phases[v_idx]
            sub_freq = osc1_freqs[v_idx][0] * 0.5
            for n in range(frames):
                sample, sub_phase = sine_wave(sub_phase, sub_freq, sample_rate)
                voice_buffer[n, 0] += sample * sub_osc_gain
                voice_buffer[n, 1] += sample * sub_osc_gain
            sub_osc_phases[v_idx] = sub_phase

        # Use the modulated osc2_morph parameter directly (modulation handled in audio engine)
        # No more hardcoded ADSR1 → morph mapping
        morph_env = np.full(frames, osc2_morph, dtype=np.float32)
        # Create arrays for AM/FM modulation (modulation handled in audio engine)
        am_env = np.full(frames, osc2_am, dtype=np.float32)
        fm_env = np.full(frames, osc2_fm, dtype=np.float32)

        if osc2_enabled:
            mod_signal = (osc1_output_dry[:, 0] + osc1_output_dry[:, 1]) * 0.5
            osc2_phases[v_idx] = oscillator_process_1d_jit(voice_buffer, frames, osc2_wavetable, osc2_phases[v_idx], osc2_freqs[v_idx], table_size_2, sample_rate, osc2_pans[v_idx], osc2_gain, True, osc2_num_unison[v_idx], osc2_wave_a_idx, osc2_wave_b_idx, morph_env, mod_signal * am_env, mod_signal * fm_env)
        
        # Process filter1 if enabled
        if filter_enabled:
            g_target, R_target = filter_params[1], filter_params[2]
            z1, z2 = filter_state[v_idx, 0:2], filter_state[v_idx, 2:4]
            g_prev, R_prev = filter_state[v_idx, 4], filter_state[v_idx, 5]
            # Use the modulated filter parameters directly (modulation handled in audio engine)
            # No more hardcoded LFO1 → filter mapping
            # Create array of zeros for cutoff_lfo since svf_process expects an array
            cutoff_lfo_array = np.zeros(frames, dtype=np.float32)
            filtered_signal, new_z1, new_z2, new_g, new_R = svf_process(voice_buffer, z1, z2, g_prev, R_prev, g_target, R_target, filter_type, cutoff_lfo_array)
            filter_state[v_idx, 0:2], filter_state[v_idx, 2:4] = new_z1, new_z2
            filter_state[v_idx, 4], filter_state[v_idx, 5] = new_g, new_R
        else: 
            filtered_signal = voice_buffer.copy()

        # Process filter2 if enabled
        if filter2_enabled:
            g2_target, R2_target = filter2_params[1], filter2_params[2]
            z1_2, z2_2 = filter2_state[v_idx, 0:2], filter2_state[v_idx, 2:4]
            g2_prev, R2_prev = filter2_state[v_idx, 4], filter2_state[v_idx, 5]
            cutoff_lfo_array = np.zeros(frames, dtype=np.float32)
            
            # Handle routing mode: series vs parallel
            if routing_mode == 0:  # Series mode (filter2 processes filter1's output)
                filtered_signal2, new_z1_2, new_z2_2, new_g2, new_R2 = svf_process(filtered_signal, z1_2, z2_2, g2_prev, R2_prev, g2_target, R2_target, filter2_type, cutoff_lfo_array)
                filtered_signal = filtered_signal2
            else:  # Parallel mode (filter2 processes original signal, then mix)
                filtered_signal2, new_z1_2, new_z2_2, new_g2, new_R2 = svf_process(voice_buffer, z1_2, z2_2, g2_prev, R2_prev, g2_target, R2_target, filter2_type, cutoff_lfo_array)
                # Mix the two filtered signals (simple average for now)
                # Ensure we maintain float32 type
                mixed = (filtered_signal + filtered_signal2) * np.float32(0.5)
                filtered_signal = mixed.astype(np.float32)
            
            filter2_state[v_idx, 0:2], filter2_state[v_idx, 2:4] = new_z1_2, new_z2_2
            filter2_state[v_idx, 4], filter2_state[v_idx, 5] = new_g2, new_R2

        # Step AMP ADSR
        amp_env, state, level, counter = adsr_process(frames, env_state[v_idx, 0], env_state[v_idx, 1], env_state[v_idx, 2], attack_samples, decay_samples, release_samples, env_state[v_idx, 3], env_state[v_idx, 4], adsr_sustain, adsr_curve)
        env_state[v_idx, 0], env_state[v_idx, 1], env_state[v_idx, 2] = state, level, counter
        if state == 4: voice_active_mask[v_idx] = False
        output_buffer += filtered_signal * amp_env.reshape(-1, 1) * voice_velocities[v_idx]

        # Step ADSR1 for modulation state keeping
        if adsr1_enabled:
            adsr1_env, a1_state, a1_level, a1_counter = adsr_process(frames, adsr1_env_state[v_idx, 0], adsr1_env_state[v_idx, 1], adsr1_env_state[v_idx, 2], adsr1_attack_samples, adsr1_decay_samples, adsr1_release_samples, adsr1_env_state[v_idx, 3], adsr1_env_state[v_idx, 4], adsr1_sustain, adsr1_curve)
            adsr1_env_state[v_idx, 0], adsr1_env_state[v_idx, 1], adsr1_env_state[v_idx, 2] = a1_state, a1_level, a1_counter
        # Step ADSR2 for modulation state keeping
        if adsr2_enabled:
            adsr2_env, a2_state, a2_level, a2_counter = adsr_process(frames, adsr2_env_state[v_idx, 0], adsr2_env_state[v_idx, 1], adsr2_env_state[v_idx, 2], adsr2_attack_samples, adsr2_decay_samples, adsr2_release_samples, adsr2_env_state[v_idx, 3], adsr2_env_state[v_idx, 4], adsr2_sustain, adsr2_curve)
            adsr2_env_state[v_idx, 0], adsr2_env_state[v_idx, 1], adsr2_env_state[v_idx, 2] = a2_state, a2_level, a2_counter

    return new_lfo1_phase, new_lfo2_phase, new_lfo3_phase, osc1_phases, osc2_phases, sub_osc_phases, env_state, adsr1_env_state, adsr2_env_state, filter_state, filter2_state, voice_active_mask
