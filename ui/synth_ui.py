import sys
import pyqtgraph as pg
import numpy as np
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                               QGroupBox, QDial, QLabel, QComboBox, QCheckBox, QSlider)
from PySide6.QtCore import Qt, QPointF
from PySide6.QtGui import QColor, QPainter, QBrush, QPen
from constants import FILTER_TYPES
from audio.wavetables import wavetable_store
from state import LfoWaveform

class XYPad(QWidget):
    def __init__(self, synth_state):
        super().__init__()
        self.synth_state = synth_state
        self.setMinimumSize(150, 150)
        self.pos = QPointF(self.synth_state.osc1.morph_x * self.width(), (1 - self.synth_state.osc1.morph_y) * self.height())

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setBrush(QBrush(QColor("#282c34")))
        painter.drawRect(self.rect())
        painter.setPen(QPen(QColor("#4b5263"), 1))
        for i in range(1, 4):
            x, y = self.width() * i / 4, self.height() * i / 4
            painter.drawLine(x, 0, x, self.height())
            painter.drawLine(0, y, self.width(), y)
        painter.setBrush(QBrush(QColor("#61afef")))
        painter.setPen(Qt.NoPen)
        painter.drawEllipse(self.pos, 8, 8)

    def mouseMoveEvent(self, event): self.pos = event.pos(); self.update_state(); self.update()
    def mousePressEvent(self, event): self.pos = event.pos(); self.update_state(); self.update()
    def update_state(self):
        x = max(0.0, min(1.0, self.pos.x() / self.width()))
        y = 1.0 - max(0.0, min(1.0, self.pos.y() / self.height()))
        self.synth_state.update_osc_param(1, 'morph_x', x)
        self.synth_state.update_osc_param(1, 'morph_y', y)

class DialWidget(QWidget):
    def __init__(self, name, value, min_val, max_val, update_func, formatter=str):
        super().__init__()
        self.update_func, self.formatter = update_func, formatter
        self.layout = QVBoxLayout(self); self.layout.setContentsMargins(0, 0, 0, 0)
        self.label = QLabel(name); self.label.setAlignment(Qt.AlignCenter)
        self.dial = QDial(); self.dial.setRange(min_val, max_val); self.dial.setValue(value); self.dial.setNotchesVisible(True); self.dial.valueChanged.connect(self.value_changed)
        self.value_label = QLabel(self.formatter(value)); self.value_label.setAlignment(Qt.AlignCenter)
        self.layout.addWidget(self.label); self.layout.addWidget(self.dial); self.layout.addWidget(self.value_label)
    def value_changed(self, value): self.value_label.setText(self.formatter(value)); self.update_func(value)

class Oscillator1Widget(QGroupBox):
    def __init__(self, synth_state):
        super().__init__("Oscillator 1"); self.synth_state = synth_state; osc_state = self.synth_state.osc1
        self.layout = QHBoxLayout(self)
        left_column = QVBoxLayout()
        self.enabled_checkbox = QCheckBox("Enabled"); self.enabled_checkbox.setChecked(osc_state.enabled); self.enabled_checkbox.stateChanged.connect(lambda v: self.synth_state.update_osc_param(1, 'enabled', bool(v)))
        left_column.addWidget(self.enabled_checkbox)
        self.xy_pad = XYPad(self.synth_state); left_column.addWidget(self.xy_pad)
        self.layout.addLayout(left_column)
        right_column = QVBoxLayout()
        self.gain_dial = DialWidget("Gain", int(osc_state.gain * 100), 0, 100, lambda v: self.synth_state.update_osc_param(1, 'gain', v / 100.0), formatter=lambda v: f"{v/100.0:.2f}")
        right_column.addWidget(self.gain_dial)
        self.detune_dial = DialWidget("Detune", int(osc_state.detune_cents), -50, 50, lambda v: self.synth_state.update_osc_param(1, 'detune_cents', v))
        right_column.addWidget(self.detune_dial)
        self.unison_voices_dial = DialWidget("Unison", osc_state.unison_voices, 1, 16, lambda v: self.synth_state.update_osc_param(1, 'unison_voices', v))
        right_column.addWidget(self.unison_voices_dial)
        self.unison_spread_dial = DialWidget("Spread", int(osc_state.unison_spread_cents), 0, 50, lambda v: self.synth_state.update_osc_param(1, 'unison_spread_cents', v))
        right_column.addWidget(self.unison_spread_dial)
        self.sub_osc_enabled_checkbox = QCheckBox("Sub Osc"); self.sub_osc_enabled_checkbox.setChecked(osc_state.sub_osc_enabled); self.sub_osc_enabled_checkbox.stateChanged.connect(lambda v: self.synth_state.update_osc_param(1, 'sub_osc_enabled', bool(v)))
        right_column.addWidget(self.sub_osc_enabled_checkbox)
        self.sub_gain_dial = DialWidget("Sub Gain", int(osc_state.sub_osc_gain * 100), 0, 100, lambda v: self.synth_state.update_osc_param(1, 'sub_osc_gain', v / 100.0), formatter=lambda v: f"{v/100.0:.2f}")
        right_column.addWidget(self.sub_gain_dial)
        self.layout.addLayout(right_column)

class Oscillator2Widget(QGroupBox):
    def __init__(self, synth_state):
        super().__init__("Oscillator 2"); self.synth_state = synth_state; osc_state = self.synth_state.osc2
        self.layout = QHBoxLayout(self)
        left_column = QVBoxLayout()
        self.enabled_checkbox = QCheckBox("Enabled"); self.enabled_checkbox.setChecked(osc_state.enabled); self.enabled_checkbox.stateChanged.connect(lambda v: self.synth_state.update_osc_param(2, 'enabled', bool(v)))
        left_column.addWidget(self.enabled_checkbox)
        self.wave_a_combo = QComboBox(); self.wave_a_combo.addItems(wavetable_store.wavetable_1d_names); self.wave_a_combo.setCurrentText(osc_state.wave_a); self.wave_a_combo.currentTextChanged.connect(lambda v: self.synth_state.update_osc_param(2, 'wave_a', v))
        left_column.addWidget(QLabel("Wave A:")); left_column.addWidget(self.wave_a_combo)
        self.wave_b_combo = QComboBox(); self.wave_b_combo.addItems(wavetable_store.wavetable_1d_names); self.wave_b_combo.setCurrentText(osc_state.wave_b); self.wave_b_combo.currentTextChanged.connect(lambda v: self.synth_state.update_osc_param(2, 'wave_b', v))
        left_column.addWidget(QLabel("Wave B:")); left_column.addWidget(self.wave_b_combo)
        self.morph_dial = DialWidget("Morph A->B", int(osc_state.morph * 100), 0, 100, lambda v: self.synth_state.update_osc_param(2, 'morph', v / 100.0), formatter=lambda v: f"{v/100.0:.2f}")
        left_column.addWidget(self.morph_dial)
        self.layout.addLayout(left_column)
        
        middle_column = QVBoxLayout()
        self.gain_dial = DialWidget("Gain", int(osc_state.gain * 100), 0, 100, lambda v: self.synth_state.update_osc_param(2, 'gain', v / 100.0), formatter=lambda v: f"{v/100.0:.2f}")
        middle_column.addWidget(self.gain_dial)
        self.detune_dial = DialWidget("Detune", int(osc_state.detune_cents), -50, 50, lambda v: self.synth_state.update_osc_param(2, 'detune_cents', v))
        middle_column.addWidget(self.detune_dial)
        self.unison_voices_dial = DialWidget("Unison", osc_state.unison_voices, 1, 16, lambda v: self.synth_state.update_osc_param(2, 'unison_voices', v))
        middle_column.addWidget(self.unison_voices_dial)
        self.unison_spread_dial = DialWidget("Spread", int(osc_state.unison_spread_cents), 0, 50, lambda v: self.synth_state.update_osc_param(2, 'unison_spread_cents', v))
        middle_column.addWidget(self.unison_spread_dial)
        self.layout.addLayout(middle_column)

        right_column = QVBoxLayout()
        right_column.addWidget(QLabel("Modulation from Osc 1:"))
        self.fm_amount_dial = DialWidget("FM", int(osc_state.fm_from_osc1*100), 0, 100, lambda v: self.synth_state.update_osc_param(2, 'fm_from_osc1', v/100.0), formatter=lambda v: f"{v/100.0:.2f}")
        self.am_amount_dial = DialWidget("AM", int(osc_state.am_from_osc1*100), 0, 100, lambda v: self.synth_state.update_osc_param(2, 'am_from_osc1', v/100.0), formatter=lambda v: f"{v/100.0:.2f}")
        right_column.addWidget(self.fm_amount_dial); right_column.addWidget(self.am_amount_dial)
        self.layout.addLayout(right_column)

class ADSRWidget(QGroupBox):
    def __init__(self, title, synth_state, adsr_state, update_func):
        super().__init__(title); self.synth_state, self.adsr_state, self.update_func = synth_state, adsr_state, update_func
        self.layout = QVBoxLayout(self)
        
        if "Morph" in title:
            self.enabled_checkbox = QCheckBox("Enabled"); self.enabled_checkbox.setChecked(self.adsr_state.enabled); self.enabled_checkbox.stateChanged.connect(lambda v: self.update('enabled', bool(v)))
            self.layout.addWidget(self.enabled_checkbox)

        self.plot_widget = pg.PlotWidget(); self.plot_widget.setBackground(None)
        plot_item = self.plot_widget.getPlotItem(); plot_item.hideAxis('left'); plot_item.hideAxis('bottom'); plot_item.getViewBox().setBorder(None)
        self.plot_widget.setYRange(0, 1.1); self.plot_curve = self.plot_widget.plot(pen={'color': '#61afef', 'width': 3})
        self.layout.addWidget(self.plot_widget)
        controls_layout = QHBoxLayout()
        self.attack_dial = DialWidget("A", int(self.adsr_state.attack_s*100), 0, 200, lambda v: self.update('attack_s', v/100.0), formatter=lambda v: f"{v/100.0:.2f}s")
        self.decay_dial = DialWidget("D", int(self.adsr_state.decay_s*100), 0, 200, lambda v: self.update('decay_s', v/100.0), formatter=lambda v: f"{v/100.0:.2f}s")
        self.sustain_dial = DialWidget("S", int(self.adsr_state.sustain_level*100), 0, 100, lambda v: self.update('sustain_level', v/100.0), formatter=lambda v: f"{v/100.0:.2f}")
        self.release_dial = DialWidget("R", int(self.adsr_state.release_s*100), 0, 500, lambda v: self.update('release_s', v/100.0), formatter=lambda v: f"{v/100.0:.2f}s")
        for dial in [self.attack_dial, self.decay_dial, self.sustain_dial, self.release_dial]: controls_layout.addWidget(dial)
        self.layout.addLayout(controls_layout)
        self.update_plot()
    def update(self, param, value): self.update_func(param, value); self.update_plot()
    def update_plot(self):
        adsr = self.adsr_state; total_time = adsr.attack_s + adsr.decay_s + 0.5 + adsr.release_s; num_points = 500
        x = np.linspace(0, total_time, num_points); y = np.zeros(num_points)
        attack_end, decay_end, sustain_end = adsr.attack_s, adsr.attack_s + adsr.decay_s, adsr.attack_s + adsr.decay_s + 0.5
        attack_mask, decay_mask, sustain_mask, release_mask = x <= attack_end, (x > attack_end) & (x <= decay_end), (x > decay_end) & (x <= sustain_end), x > sustain_end
        if adsr.attack_s > 0: y[attack_mask] = (x[attack_mask] / adsr.attack_s)
        if adsr.decay_s > 0: y[decay_mask] = 1.0 - (x[decay_mask] - attack_end) / adsr.decay_s * (1.0 - adsr.sustain_level)
        y[sustain_mask] = adsr.sustain_level
        if adsr.release_s > 0: y[release_mask] = adsr.sustain_level * (1 - (x[release_mask] - sustain_end) / adsr.release_s)
        self.plot_curve.setData(x, np.maximum(0, y))

class FilterWidget(QGroupBox):
    def __init__(self, synth_state):
        super().__init__("Filter"); self.synth_state = synth_state; filter_state = self.synth_state.filter
        self.layout = QHBoxLayout(self)
        left_column = QVBoxLayout()
        self.enabled_checkbox = QCheckBox("Enabled"); self.enabled_checkbox.setChecked(filter_state.enabled); self.enabled_checkbox.stateChanged.connect(lambda v: self.synth_state.update_filter('enabled', bool(v)))
        left_column.addWidget(self.enabled_checkbox)
        self.type_combo = QComboBox(); self.type_combo.addItems(FILTER_TYPES); self.type_combo.setCurrentText(filter_state.filter_type); self.type_combo.currentTextChanged.connect(lambda v: self.synth_state.update_filter('filter_type', v))
        left_column.addWidget(QLabel("Type:")); left_column.addWidget(self.type_combo)
        self.layout.addLayout(left_column)
        right_column = QVBoxLayout()
        self.cutoff_dial = DialWidget("Cutoff", int(np.log10(filter_state.cutoff)*100), 130, 430, lambda v: self.synth_state.update_filter('cutoff', 10**(v/100.0)), formatter=lambda v: f"{10**(v/100.0):.0f} Hz")
        self.resonance_dial = DialWidget("Resonance", int(filter_state.resonance*10), 1, 100, lambda v: self.synth_state.update_filter('resonance', v/10.0), formatter=lambda v: f"{v/10.0:.1f}")
        right_column.addWidget(self.cutoff_dial); right_column.addWidget(self.resonance_dial)
        self.layout.addLayout(right_column)

class LFOWidget(QGroupBox):
    def __init__(self, title, synth_state, lfo_state, update_func):
        super().__init__(title)
        self.synth_state = synth_state
        self.lfo_state = lfo_state
        self.update_func = update_func

        self.layout = QHBoxLayout(self)
        
        left_column = QVBoxLayout()
        self.enabled_checkbox = QCheckBox("Enabled"); self.enabled_checkbox.setChecked(self.lfo_state.enabled); self.enabled_checkbox.stateChanged.connect(lambda v: self.update_func('enabled', bool(v)))
        left_column.addWidget(self.enabled_checkbox)
        self.waveform_combo = QComboBox(); self.waveform_combo.addItems(LfoWaveform.__args__); self.waveform_combo.setCurrentText(self.lfo_state.waveform); self.waveform_combo.currentTextChanged.connect(lambda v: self.update_func('waveform', v))
        left_column.addWidget(QLabel("Wave:")); left_column.addWidget(self.waveform_combo)
        self.rate_dial = DialWidget("Rate", int(self.lfo_state.rate_hz*100), 1, 2000, lambda v: self.update_func('rate_hz', v/100.0), formatter=lambda v: f"{v/100.0:.2f} Hz")
        left_column.addWidget(self.rate_dial)
        self.layout.addLayout(left_column)

        right_column = QVBoxLayout()
        self.mod_amount_dial = DialWidget("Amount", int(self.lfo_state.mod_amount*100), 0, 100, lambda v: self.update_func('mod_amount', v/100.0), formatter=lambda v: f"{v/100.0:.2f}")
        right_column.addWidget(self.mod_amount_dial)
        self.layout.addLayout(right_column)

class SynthUI(QWidget):
    def __init__(self, synth_state):
        super().__init__(); self.synth_state = synth_state
        self.layout = QHBoxLayout(self)
        
        osc_column = QVBoxLayout()
        self.osc1 = Oscillator1Widget(self.synth_state)
        self.osc2 = Oscillator2Widget(self.synth_state)
        osc_column.addWidget(self.osc1)
        osc_column.addWidget(self.osc2)
        self.layout.addLayout(osc_column)

        mod_column = QVBoxLayout()
        self.morph_adsr = ADSRWidget("Morph Envelope", self.synth_state, self.synth_state.morph_adsr, self.synth_state.update_morph_adsr)
        mod_column.addWidget(self.morph_adsr)
        self.lfo_filter = LFOWidget("LFO Filter", self.synth_state, self.synth_state.lfo_filter, self.synth_state.update_lfo_filter)
        mod_column.addWidget(self.lfo_filter)
        self.lfo_osc1_x = LFOWidget("LFO Osc1 X", self.synth_state, self.synth_state.lfo_osc1_x, self.synth_state.update_lfo_osc1_x)
        mod_column.addWidget(self.lfo_osc1_x)
        self.lfo_osc1_y = LFOWidget("LFO Osc1 Y", self.synth_state, self.synth_state.lfo_osc1_y, self.synth_state.update_lfo_osc1_y)
        mod_column.addWidget(self.lfo_osc1_y)
        self.layout.addLayout(mod_column)

        right_column = QVBoxLayout()
        self.filter = FilterWidget(self.synth_state)
        right_column.addWidget(self.filter)
        master_group = QGroupBox("Master")
        master_layout = QHBoxLayout(master_group)
        self.master_gain_dial = DialWidget("Gain", int(self.synth_state.master_gain*100), 0, 100, lambda v: setattr(self.synth_state, 'master_gain', v/100.0), formatter=lambda v: f"{v/100.0:.2f}")
        master_layout.addWidget(self.master_gain_dial)
        right_column.addWidget(master_group)
        self.amp_adsr = ADSRWidget("Amp Envelope", self.synth_state, self.synth_state.adsr, self.synth_state.update_adsr)
        right_column.addWidget(self.amp_adsr)
        self.layout.addLayout(right_column)

if __name__ == '__main__':
    app = QApplication(sys.argv)
    from state import SynthState
    main_window = QMainWindow()
    synth_ui = SynthUI(SynthState())
    main_window.setCentralWidget(synth_ui)
    main_window.show()
    sys.exit(app.exec())