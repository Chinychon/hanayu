import sys
import pyqtgraph as pg
import numpy as np
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                               QGroupBox, QDial, QLabel, QComboBox, QCheckBox, QSlider)
from PySide6.QtCore import Qt, QPointF
from PySide6.QtGui import QColor, QPainter, QBrush, QPen
from constants import FILTER_TYPES
from audio.wavetables import wavetable_store
from state import ModTarget

class XYPad(QWidget):
    def __init__(self, synth_state):
        super().__init__()
        self.synth_state = synth_state
        self.setMinimumSize(200, 200)
        self.pos = QPointF(
            self.synth_state.osc1.morph_x * self.width(),
            (1 - self.synth_state.osc1.morph_y) * self.height()
        )

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        
        # Background
        painter.setBrush(QBrush(QColor("#282c34")))
        painter.drawRect(self.rect())
        
        # Grid
        painter.setPen(QPen(QColor("#4b5263"), 1))
        for i in range(1, 5):
            x = self.width() * i / 5
            y = self.height() * i / 5
            painter.drawLine(x, 0, x, self.height())
            painter.drawLine(0, y, self.width(), y)
            
        # Dot
        painter.setBrush(QBrush(QColor("#61afef")))
        painter.setPen(Qt.NoPen)
        painter.drawEllipse(self.pos, 10, 10)

    def mouseMoveEvent(self, event):
        self.pos = event.pos()
        self.update_state()
        self.update()

    def mousePressEvent(self, event):
        self.pos = event.pos()
        self.update_state()
        self.update()

    def update_state(self):
        x = max(0.0, min(1.0, self.pos.x() / self.width()))
        y = 1.0 - max(0.0, min(1.0, self.pos.y() / self.height()))
        self.synth_state.update_osc_param(1, 'morph_x', x)
        self.synth_state.update_osc_param(1, 'morph_y', y)

class DialWidget(QWidget):
    def __init__(self, name, value, min_val, max_val, update_func, formatter=str):
        super().__init__()
        self.update_func = update_func
        self.formatter = formatter
        
        self.layout = QVBoxLayout(self)
        self.layout.setContentsMargins(0, 0, 0, 0)
        
        self.label = QLabel(name)
        self.label.setAlignment(Qt.AlignCenter)
        
        self.dial = QDial()
        self.dial.setRange(min_val, max_val)
        self.dial.setValue(value)
        self.dial.setNotchesVisible(True)
        self.dial.valueChanged.connect(self.value_changed)
        
        self.value_label = QLabel(self.formatter(value))
        self.value_label.setAlignment(Qt.AlignCenter)
        
        self.layout.addWidget(self.label)
        self.layout.addWidget(self.dial)
        self.layout.addWidget(self.value_label)

    def value_changed(self, value):
        self.value_label.setText(self.formatter(value))
        self.update_func(value)

class Oscillator1Widget(QGroupBox):
    def __init__(self, synth_state):
        super().__init__("Oscillator 1 - 2D Wavetable")
        self.synth_state = synth_state
        osc_state = self.synth_state.osc1

        self.layout = QHBoxLayout(self)
        
        # Left Column: XY Pad and basic controls
        left_column = QVBoxLayout()
        self.enabled_checkbox = QCheckBox("Enabled")
        self.enabled_checkbox.setChecked(osc_state.enabled)
        self.enabled_checkbox.stateChanged.connect(lambda v: self.synth_state.update_osc_param(1, 'enabled', bool(v)))
        left_column.addWidget(self.enabled_checkbox)
        
        self.xy_pad = XYPad(self.synth_state)
        left_column.addWidget(self.xy_pad)
        self.layout.addLayout(left_column)

        # Middle Column: Dials for other params
        middle_column = QVBoxLayout()
        self.gain_dial = DialWidget("Gain", int(osc_state.gain * 100), 0, 100, 
                                    lambda v: self.synth_state.update_osc_param(1, 'gain', v / 100.0),
                                    formatter=lambda v: f"{v/100.0:.2f}")
        middle_column.addWidget(self.gain_dial)
        
        self.detune_dial = DialWidget("Detune", int(osc_state.detune_cents), -50, 50,
                                      lambda v: self.synth_state.update_osc_param(1, 'detune_cents', v))
        middle_column.addWidget(self.detune_dial)
        
        self.unison_voices_dial = DialWidget("Unison", osc_state.unison_voices, 1, 16,
                                             lambda v: self.synth_state.update_osc_param(1, 'unison_voices', v))
        middle_column.addWidget(self.unison_voices_dial)
        
        self.unison_spread_dial = DialWidget("Spread", int(osc_state.unison_spread_cents), 0, 50,
                                             lambda v: self.synth_state.update_osc_param(1, 'unison_spread_cents', v))
        middle_column.addWidget(self.unison_spread_dial)
        self.layout.addLayout(middle_column)

        # Right Column: Modulation
        right_column = QVBoxLayout()
        self.mod_target_combo = QComboBox()
        self.mod_target_combo.addItems(ModTarget.__args__)
        self.mod_target_combo.setCurrentText(osc_state.mod_target)
        self.mod_target_combo.currentTextChanged.connect(lambda v: self.synth_state.update_osc_param(1, 'mod_target', v))
        right_column.addWidget(QLabel("Mod Target:"))
        right_column.addWidget(self.mod_target_combo)

        self.mod_amount_dial = DialWidget("Mod Amount", int(osc_state.mod_amount * 100), 0, 100,
                                          lambda v: self.synth_state.update_osc_param(1, 'mod_amount', v / 100.0),
                                          formatter=lambda v: f"{v/100.0:.2f}")
        right_column.addWidget(self.mod_amount_dial)
        self.layout.addLayout(right_column)


class Oscillator2Widget(QGroupBox):
    def __init__(self, synth_state):
        super().__init__("Oscillator 2 - 1D Wavetable")
        self.synth_state = synth_state
        osc_state = self.synth_state.osc2

        self.layout = QHBoxLayout(self)

        # Left Column: Waveform selection and morph
        left_column = QVBoxLayout()
        self.enabled_checkbox = QCheckBox("Enabled")
        self.enabled_checkbox.setChecked(osc_state.enabled)
        self.enabled_checkbox.stateChanged.connect(lambda v: self.synth_state.update_osc_param(2, 'enabled', bool(v)))
        left_column.addWidget(self.enabled_checkbox)

        self.wave_a_combo = QComboBox()
        self.wave_a_combo.addItems(wavetable_store.wavetable_1d_names)
        self.wave_a_combo.setCurrentText(osc_state.wave_a)
        self.wave_a_combo.currentTextChanged.connect(lambda v: self.synth_state.update_osc_param(2, 'wave_a', v))
        left_column.addWidget(QLabel("Wave A:"))
        left_column.addWidget(self.wave_a_combo)

        self.wave_b_combo = QComboBox()
        self.wave_b_combo.addItems(wavetable_store.wavetable_1d_names)
        self.wave_b_combo.setCurrentText(osc_state.wave_b)
        self.wave_b_combo.currentTextChanged.connect(lambda v: self.synth_state.update_osc_param(2, 'wave_b', v))
        left_column.addWidget(QLabel("Wave B:"))
        left_column.addWidget(self.wave_b_combo)

        self.morph_slider = QSlider(Qt.Horizontal)
        self.morph_slider.setRange(0, 100)
        self.morph_slider.setValue(int(osc_state.morph * 100))
        self.morph_slider.valueChanged.connect(lambda v: self.synth_state.update_osc_param(2, 'morph', v / 100.0))
        left_column.addWidget(QLabel("Morph A->B:"))
        left_column.addWidget(self.morph_slider)
        self.layout.addLayout(left_column)

        # Right Column: Dials
        right_column = QVBoxLayout()
        self.gain_dial = DialWidget("Gain", int(osc_state.gain * 100), 0, 100,
                                    lambda v: self.synth_state.update_osc_param(2, 'gain', v / 100.0),
                                    formatter=lambda v: f"{v/100.0:.2f}")
        right_column.addWidget(self.gain_dial)
        
        self.detune_dial = DialWidget("Detune", int(osc_state.detune_cents), -50, 50,
                                      lambda v: self.synth_state.update_osc_param(2, 'detune_cents', v))
        right_column.addWidget(self.detune_dial)
        
        self.unison_voices_dial = DialWidget("Unison", osc_state.unison_voices, 1, 16,
                                             lambda v: self.synth_state.update_osc_param(2, 'unison_voices', v))
        right_column.addWidget(self.unison_voices_dial)
        
        self.unison_spread_dial = DialWidget("Spread", int(osc_state.unison_spread_cents), 0, 50,
                                             lambda v: self.synth_state.update_osc_param(2, 'unison_spread_cents', v))
        right_column.addWidget(self.unison_spread_dial)
        self.layout.addLayout(right_column)

class ADSRWidget(QGroupBox):
    def __init__(self, synth_state):
        super().__init__("ADSR Envelope")
        self.synth_state = synth_state
        self.layout = QVBoxLayout(self)

        self.plot_widget = pg.PlotWidget()
        self.plot_widget.setBackground(None)
        plot_item = self.plot_widget.getPlotItem()
        plot_item.hideAxis('left')
        plot_item.hideAxis('bottom')
        plot_item.getViewBox().setBorder(None)
        self.plot_widget.setYRange(0, 1.1)
        self.plot_curve = self.plot_widget.plot(pen={'color': '#61afef', 'width': 3})
        self.layout.addWidget(self.plot_widget)

        controls_layout = QHBoxLayout()
        self.attack_dial = DialWidget("Attack", int(self.synth_state.adsr.attack_s * 100), 0, 200, self.update_attack, formatter=lambda v: f"{v/100.0:.2f}s")
        self.decay_dial = DialWidget("Decay", int(self.synth_state.adsr.decay_s * 100), 0, 200, self.update_decay, formatter=lambda v: f"{v/100.0:.2f}s")
        self.sustain_dial = DialWidget("Sustain", int(self.synth_state.adsr.sustain_level * 100), 0, 100, self.update_sustain, formatter=lambda v: f"{v/100.0:.2f}")
        self.release_dial = DialWidget("Release", int(self.synth_state.adsr.release_s * 100), 0, 500, self.update_release, formatter=lambda v: f"{v/100.0:.2f}s")
        controls_layout.addWidget(self.attack_dial)
        controls_layout.addWidget(self.decay_dial)
        controls_layout.addWidget(self.sustain_dial)
        controls_layout.addWidget(self.release_dial)
        self.layout.addLayout(controls_layout)

        self.update_plot()

    def update_plot(self):
        adsr = self.synth_state.adsr
        total_time = adsr.attack_s + adsr.decay_s + 0.5 + adsr.release_s
        num_points = 500
        x = np.linspace(0, total_time, num_points)
        y = np.zeros(num_points)
        
        attack_end = adsr.attack_s
        decay_end = attack_end + adsr.decay_s
        sustain_end = decay_end + 0.5

        attack_mask = x <= attack_end
        decay_mask = (x > attack_end) & (x <= decay_end)
        sustain_mask = (x > decay_end) & (x <= sustain_end)
        release_mask = x > sustain_end

        y[attack_mask] = (x[attack_mask] / attack_end)
        y[decay_mask] = 1.0 - (x[decay_mask] - attack_end) / adsr.decay_s * (1.0 - adsr.sustain_level)
        y[sustain_mask] = adsr.sustain_level
        y[release_mask] = adsr.sustain_level * (1 - (x[release_mask] - sustain_end) / adsr.release_s)
        
        self.plot_curve.setData(x, np.maximum(0, y))

    def update_attack(self, value):
        self.synth_state.update_adsr('attack_s', value / 100.0)
        self.update_plot()
    def update_decay(self, value):
        self.synth_state.update_adsr('decay_s', value / 100.0)
        self.update_plot()
    def update_sustain(self, value):
        self.synth_state.update_adsr('sustain_level', value / 100.0)
        self.update_plot()
    def update_release(self, value):
        self.synth_state.update_adsr('release_s', value / 100.0)
        self.update_plot()

class FilterWidget(QGroupBox):
    def __init__(self, synth_state):
        super().__init__("Filter")
        self.synth_state = synth_state
        filter_state = self.synth_state.filter
        self.layout = QHBoxLayout(self)

        left_column = QVBoxLayout()
        self.enabled_checkbox = QCheckBox("Enabled")
        self.enabled_checkbox.setChecked(filter_state.enabled)
        self.enabled_checkbox.stateChanged.connect(lambda v: self.synth_state.update_filter('enabled', bool(v)))
        left_column.addWidget(self.enabled_checkbox)
        
        self.type_combo = QComboBox()
        self.type_combo.addItems(FILTER_TYPES)
        self.type_combo.setCurrentText(filter_state.filter_type)
        self.type_combo.currentTextChanged.connect(lambda v: self.synth_state.update_filter('filter_type', v))
        left_column.addWidget(QLabel("Type:"))
        left_column.addWidget(self.type_combo)
        self.layout.addLayout(left_column)

        right_column = QVBoxLayout()
        self.cutoff_dial = DialWidget("Cutoff", int(np.log10(filter_state.cutoff) * 100), 130, 430, 
                                      lambda v: self.synth_state.update_filter('cutoff', 10**(v / 100.0)),
                                      formatter=lambda v: f"{10**(v/100.0):.0f} Hz")
        self.resonance_dial = DialWidget("Resonance", int(filter_state.resonance * 10), 1, 100,
                                         lambda v: self.synth_state.update_filter('resonance', v / 10.0),
                                         formatter=lambda v: f"{v/10.0:.1f}")
        right_column.addWidget(self.cutoff_dial)
        right_column.addWidget(self.resonance_dial)
        self.layout.addLayout(right_column)

class SynthUI(QWidget):
    def __init__(self, synth_state):
        super().__init__()
        self.synth_state = synth_state
        self.layout = QHBoxLayout(self)
        
        self.osc1 = Oscillator1Widget(self.synth_state)
        self.layout.addWidget(self.osc1)
        
        self.osc2 = Oscillator2Widget(self.synth_state)
        self.layout.addWidget(self.osc2)
        
        v_layout = QVBoxLayout()
        self.filter = FilterWidget(self.synth_state)
        v_layout.addWidget(self.filter)
        
        master_group = QGroupBox("Master")
        master_group_layout = QHBoxLayout(master_group)
        self.master_gain_dial = DialWidget("Gain", int(self.synth_state.master_gain * 100), 0, 100,
                                           lambda v: setattr(self.synth_state, 'master_gain', v / 100.0),
                                           formatter=lambda v: f"{v/100.0:.2f}")
        master_group_layout.addWidget(self.master_gain_dial)
        v_layout.addWidget(master_group)
        self.layout.addLayout(v_layout)

        self.adsr = ADSRWidget(self.synth_state)
        self.layout.addWidget(self.adsr)

if __name__ == '__main__':
    app = QApplication(sys.argv)
    from state import SynthState
    main_window = QMainWindow()
    synth_ui = SynthUI(SynthState())
    main_window.setCentralWidget(synth_ui)
    main_window.show()
    sys.exit(app.exec())