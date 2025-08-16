import numpy as np

class ADSREnvelope:
    def __init__(self, sample_rate, attack_s=0.01, decay_s=0.1, sustain_level=0.7, release_s=0.2, curve=0.5):
        self.sample_rate = sample_rate
        self.set_params(attack_s, decay_s, sustain_level, release_s, curve)
        
        self._state = 'idle'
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
        self._counter = 0
        self.attack_samples = max(1, int(self.attack_s * self.sample_rate))
        self.decay_samples = max(1, int(self.decay_s * self.sample_rate))

    def note_off(self):
        if self._state != 'idle':
            self._state = 'release'
            self.release_start_level = self._level
            self._counter = 0
            self.release_samples = max(1, int(self.release_s * self.sample_rate))

    @property
    def is_active(self):
        return self._state != 'idle'

    def process(self, frames):
        output = np.zeros(frames, dtype=np.float32)
        for i in range(frames):
            if self._state == 'attack':
                if self._counter >= self.attack_samples:
                    self._level = 1.0
                    self._state = 'decay'
                    self._counter = 0
                else:
                    progress = self._counter / self.attack_samples
                    curved_progress = progress ** (1 - self.curve)
                    self._level = self.attack_start_level + (1.0 - self.attack_start_level) * curved_progress
                    self._counter += 1
            
            elif self._state == 'decay':
                if self._counter >= self.decay_samples:
                    self._level = self.sustain_level
                    self._state = 'sustain'
                else:
                    progress = self._counter / self.decay_samples
                    curved_progress = progress ** (1 - self.curve)
                    self._level = 1.0 - (1.0 - self.sustain_level) * curved_progress
                    self._counter += 1

            elif self._state == 'sustain':
                self._level = self.sustain_level

            elif self._state == 'release':
                if self._counter >= self.release_samples:
                    self._level = 0.0
                    self._state = 'idle'
                else:
                    progress = self._counter / self.release_samples
                    curved_progress = progress ** (1 - self.curve)
                    self._level = self.release_start_level * (1 - curved_progress)
                    self._counter += 1
            
            else: # idle
                self._level = 0.0
            
            output[i] = self._level
            
        return output.reshape(-1, 1)
