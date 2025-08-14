import numpy as np

class ADSREnvelope:
    def __init__(self, sample_rate, attack_s=0.01, decay_s=0.1, sustain_level=0.7, release_s=0.2):
        self.sample_rate = sample_rate
        self.attack_s = attack_s
        self.decay_s = decay_s
        self.sustain_level = sustain_level
        self.release_s = release_s
        self._state = 'idle'
        self._level = 0.0
        self.release_level = 0.0
        self.declick_s = 0.001  # 1ms de-clicking ramp

    def note_on(self):
        self._state = 'attack'

    def note_off(self):
        self._state = 'release'
        self.release_level = self._level

    @property
    def is_active(self):
        return self._state != 'idle'

    def process(self, frames):
        output = np.zeros(frames)
        for i in range(frames):
            if self._state == 'attack':
                effective_attack_s = max(self.attack_s, self.declick_s)
                self._level += 1.0 / (effective_attack_s * self.sample_rate)
                if self._level >= 1.0:
                    self._level = 1.0
                    self._state = 'decay'
            elif self._state == 'decay':
                self._level -= (1.0 - self.sustain_level) / max(1, self.decay_s * self.sample_rate)
                if self._level <= self.sustain_level:
                    self._level = self.sustain_level
                    self._state = 'sustain'
            elif self._state == 'sustain':
                self._level = self.sustain_level
            elif self._state == 'release':
                effective_release_s = max(self.release_s, self.declick_s)
                self._level -= self.release_level / (effective_release_s * self.sample_rate)
                if self._level <= 0.0:
                    self._level = 0.0
                    self._state = 'idle'
            output[i] = self._level
        return output.reshape(-1, 1)
