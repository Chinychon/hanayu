import numpy as np
from .utils import adsr_process

class ADSREnvelope:
    def __init__(self, sample_rate, attack_s=0.01, decay_s=0.1, sustain_level=0.7, release_s=0.2, curve=0.5):
        self.sample_rate = sample_rate
        self.set_params(attack_s, decay_s, sustain_level, release_s, curve)
        
        self._state = 'idle'
        self._state_int = 4
        self._level = 0.0
        self.release_start_level = 0.0
        self.attack_start_level = 0.0
        self._counter = 0
        self.attack_samples = 0
        self.decay_samples = 0
        self.release_samples = 0

    def set_params(self, attack_s, decay_s, sustain_level, release_s, curve):
        self.attack_s = attack_s
        self.decay_s = decay_s
        self.sustain_level = sustain_level
        self.release_s = release_s
        self.curve = np.clip(curve, 0.0, 0.99)

    def note_on(self):
        self.attack_start_level = self._level
        self._state = 'attack'
        self._state_int = 0
        self._counter = 0
        self.attack_samples = max(1, int(self.attack_s * self.sample_rate))
        self.decay_samples = max(1, int(self.decay_s * self.sample_rate))

    def note_off(self):
        if self._state != 'idle' and self._state != 'release':
            self._state = 'release'
            self._state_int = 3
            self.release_start_level = self._level
            self._counter = 0
            self.release_samples = max(1, int(self.release_s * self.sample_rate))

    @property
    def is_active(self):
        return self._state != 'idle'

    def process(self, frames):
        output, self._state_int, self._level, self._counter = adsr_process(
            frames, self._state_int, self._level, self._counter, self.attack_samples, self.decay_samples,
            self.release_samples, self.attack_start_level, self.release_start_level,
            self.sustain_level, self.curve
        )
        
        state_map = {0: 'attack', 1: 'decay', 2: 'sustain', 3: 'release', 4: 'idle'}
        self._state = state_map[self._state_int]
        
        return output.reshape(-1, 1)
