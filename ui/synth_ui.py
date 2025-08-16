import sys
import pyqtgraph as pg
import numpy as np
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                               QGroupBox, QDial, QLabel, QComboBox, QCheckBox)
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPainter
from constants import OSCILLATOR_WAVEFORMS, FILTER_TYPES

class ToggleSwitch(QCheckBox):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(50, 25)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        
        if self.isChecked():
            painter.setBrush(QColor("#61afef"))
        else:
            painter.setBrush(QColor("#3b4048"))
            
        painter.setPen(Qt.NoPen)
        painter.drawRoundedRect(0, 0, self.width(), self.height(), 12.5, 12.5)
        
        painter.setBrush(QColor("#abb2bf"))
        handle_pos = self.width() - 20 if self.isChecked() else 5
        painter.drawEllipse(handle_pos, 2.5, 15, 15)

class DialWidget(QWidget):
    def __init__(self, name, value, min_val, max_val, synth_state, update_func):
        super().__init__()
        self.synth_state = synth_state
        self.update_func = update_func
        
        self.layout = QVBoxLayout(self)
        self.layout.setContentsMargins(0, 0, 0, 0)
        
        self.label = QLabel(name)
        self.label.setAlignment(Qt.AlignCenter)
        
        self.dial = QDial()
        self.dial.setRange(min_val, max_val)
        self.dial.setValue(value)
        self.dial.setNotchesVisible(True)
        self.dial.valueChanged.connect(self.value_changed)
        
        self.value_label = QLabel(str(value))
        self.value_label.setAlignment(Qt.AlignCenter)
        
        self.layout.addWidget(self.label)
        self.layout.addWidget(self.dial)
        self.layout.addWidget(self.value_label)

    def value_changed(self, value):
        self.value_label.setText(str(value))
        self.update_func(value)

class GroupBoxWidget(QWidget):
    def __init__(self, title, synth_state):
        super().__init__()
        self.synth_state = synth_state
        self.layout = QVBoxLayout(self)
        self.group_box = QGroupBox(title)
        self.layout.addWidget(self.group_box)
        self.group_layout = QHBoxLayout()
        self.group_box.setLayout(self.group_layout)

class OscillatorWidget(GroupBoxWidget):
    def __init__(self, title, state_key, synth_state):
        super().__init__(title, synth_state)
        self.state_key = state_key
        osc_state = getattr(self.synth_state, self.state_key)

        left_column = QVBoxLayout()
        self.enabled_checkbox = QCheckBox("Enabled")
        self.enabled_checkbox.setChecked(osc_state.enabled)
        self.enabled_checkbox.stateChanged.connect(self.update_enabled)
        left_column.addWidget(self.enabled_checkbox)
        
        self.waveform_combo = QComboBox()
        self.waveform_combo.addItems(OSCILLATOR_WAVEFORMS)
        self.waveform_combo.setCurrentText(osc_state.waveform)
        self.waveform_combo.currentTextChanged.connect(self.update_waveform)
        left_column.addWidget(QLabel("Waveform:"))
        left_column.addWidget(self.waveform_combo)

        self.volume_dial = DialWidget("Volume", int(osc_state.gain * 100), 0, 100, self.synth_state, self.update_volume)
        left_column.addWidget(self.volume_dial)
        
        self.group_layout.addLayout(left_column)

        right_column = QVBoxLayout()
        self.detune_dial = DialWidget("Detune", int(osc_state.detune_cents), -50, 50, self.synth_state, self.update_detune)
        right_column.addWidget(self.detune_dial)
        self.unison_voices_dial = DialWidget("Unison Voices", osc_state.unison_voices, 0, 16, self.synth_state, self.update_unison_voices)
        right_column.addWidget(self.unison_voices_dial)
        self.unison_spread_dial = DialWidget("Unison Spread", int(osc_state.unison_spread_cents), 0, 50, self.synth_state, self.update_unison_spread)
        right_column.addWidget(self.unison_spread_dial)
        
        self.group_layout.addLayout(right_column)

    def update_enabled(self, state):
        self.synth_state.update_osc_param(self.state_key, 'enabled', bool(state))
    def update_waveform(self, value):
        self.synth_state.update_osc_param(self.state_key, 'waveform', value)
    def update_volume(self, value):
        self.synth_state.update_osc_param(self.state_key, 'gain', value / 100.0)
    def update_detune(self, value):
        self.synth_state.update_osc_param(self.state_key, 'detune_cents', value)
    def update_unison_voices(self, value):
        self.synth_state.update_osc_param(self.state_key, 'unison_voices', value)
    def update_unison_spread(self, value):
        self.synth_state.update_osc_param(self.state_key, 'unison_spread_cents', value)

class ADSRWidget(GroupBoxWidget):
    def __init__(self, synth_state):
        super().__init__("ADSR Envelope", synth_state)
        self.group_layout.setDirection(QVBoxLayout.TopToBottom)

        self.plot_widget = pg.PlotWidget()
        self.plot_widget.setBackground(None)
        plot_item = self.plot_widget.getPlotItem()
        plot_item.hideAxis('left')
        plot_item.hideAxis('bottom')
        plot_item.getViewBox().setBorder(None)
        self.plot_widget.setYRange(0, 1.1)
        self.plot_curve = self.plot_widget.plot(pen={'color': '#61afef', 'width': 3})
        self.group_layout.addWidget(self.plot_widget)

        controls_layout = QHBoxLayout()
        self.attack_dial = DialWidget("Attack", int(self.synth_state.adsr.attack_s * 100), 0, 200, self.synth_state, self.update_attack)
        self.decay_dial = DialWidget("Decay", int(self.synth_state.adsr.decay_s * 100), 0, 200, self.synth_state, self.update_decay)
        self.sustain_dial = DialWidget("Sustain", int(self.synth_state.adsr.sustain_level * 100), 0, 100, self.synth_state, self.update_sustain)
        self.release_dial = DialWidget("Release", int(self.synth_state.adsr.release_s * 100), 0, 500, self.synth_state, self.update_release)
        controls_layout.addWidget(self.attack_dial)
        controls_layout.addWidget(self.decay_dial)
        controls_layout.addWidget(self.sustain_dial)
        controls_layout.addWidget(self.release_dial)
        self.group_layout.addLayout(controls_layout)

        curve_layout = QHBoxLayout()
        curve_layout.addStretch()
        curve_layout.addWidget(QLabel("Linear"))
        self.curve_toggle = ToggleSwitch()
        self.curve_toggle.toggled.connect(self.update_curve)
        curve_layout.addWidget(self.curve_toggle)
        curve_layout.addWidget(QLabel("Exponential"))
        curve_layout.addStretch()
        self.group_layout.addLayout(curve_layout)

        self.update_plot()

    def update_plot(self):
        adsr = self.synth_state.adsr
        total_time = adsr.attack_s + adsr.decay_s + 1.0 + adsr.release_s
        num_points = 500
        x = np.linspace(0, total_time, num_points)
        y = np.zeros(num_points)

        attack_points = int(num_points * (adsr.attack_s / total_time))
        decay_points = int(num_points * (adsr.decay_s / total_time))
        sustain_points = int(num_points * (1.0 / total_time))
        release_points = num_points - attack_points - decay_points - sustain_points

        curve_power = 1 / adsr.curve if adsr.curve > 0 else 1
        
        y[:attack_points] = np.linspace(0, 1, attack_points) ** curve_power
        y[attack_points:attack_points+decay_points] = (1 - np.linspace(0, 1, decay_points) ** curve_power) * (1 - adsr.sustain_level) + adsr.sustain_level
        y[attack_points+decay_points:attack_points+decay_points+sustain_points] = adsr.sustain_level
        y[attack_points+decay_points+sustain_points:] = adsr.sustain_level * (1 - np.linspace(0, 1, release_points) ** curve_power)

        self.plot_curve.setData(x, y)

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
    def update_curve(self, value):
        self.synth_state.update_adsr('curve', 0.5 if value else 1.0)
        self.update_plot()

class FilterWidget(GroupBoxWidget):
    def __init__(self, synth_state):
        super().__init__("Filter", synth_state)
        filter_state = self.synth_state.filter

        left_column = QVBoxLayout()
        self.enabled_checkbox = QCheckBox("Enabled")
        self.enabled_checkbox.setChecked(filter_state.enabled)
        self.enabled_checkbox.stateChanged.connect(self.update_enabled)
        left_column.addWidget(self.enabled_checkbox)
        
        self.type_combo = QComboBox()
        self.type_combo.addItems(FILTER_TYPES)
        self.type_combo.setCurrentText(filter_state.filter_type)
        self.type_combo.currentTextChanged.connect(self.update_type)
        left_column.addWidget(QLabel("Type:"))
        left_column.addWidget(self.type_combo)
        
        self.group_layout.addLayout(left_column)

        right_column = QVBoxLayout()
        self.cutoff_dial = DialWidget("Cutoff", int(np.log10(filter_state.cutoff) * 100), 130, 430, self.synth_state, self.update_cutoff)
        self.resonance_dial = DialWidget("Resonance", int(filter_state.resonance * 10), 1, 100, self.synth_state, self.update_resonance)
        right_column.addWidget(self.cutoff_dial)
        right_column.addWidget(self.resonance_dial)
        self.group_layout.addLayout(right_column)

    def update_enabled(self, state):
        self.synth_state.update_filter('enabled', bool(state))
    def update_type(self, value):
        self.synth_state.update_filter('filter_type', value)
    def update_cutoff(self, value):
        self.synth_state.update_filter('cutoff', 10**(value / 100.0))
    def update_resonance(self, value):
        self.synth_state.update_filter('resonance', value / 10.0)

class SynthUI(QWidget):
    def __init__(self, synth_state, envelope_queue, plot_control_queue):
        super().__init__()
        self.synth_state = synth_state
        self.envelope_queue = envelope_queue
        self.plot_control_queue = plot_control_queue
        self.layout = QHBoxLayout(self)
        self.osc1 = OscillatorWidget("Oscillator 1", "osc1", self.synth_state)
        self.layout.addWidget(self.osc1)
        self.osc2 = OscillatorWidget("Oscillator 2", "osc2", self.synth_state)
        self.layout.addWidget(self.osc2)
        self.filter = FilterWidget(self.synth_state)
        self.layout.addWidget(self.filter)
        self.adsr = ADSRWidget(self.synth_state)
        self.layout.addWidget(self.adsr)
        
        master_layout = QVBoxLayout()
        master_group = QGroupBox("Master")
        master_layout.addWidget(master_group)
        
        master_group_layout = QHBoxLayout()
        master_group.setLayout(master_group_layout)
        
        self.master_gain_dial = DialWidget("Gain", int(self.synth_state.master_gain * 100), 0, 100, self.synth_state, self.update_master_gain)
        master_group_layout.addWidget(self.master_gain_dial)
        
        self.layout.addLayout(master_layout)

    def update_master_gain(self, value):
        self.synth_state.master_gain = value / 100.0

if __name__ == '__main__':
    app = QApplication(sys.argv)
    from state import SynthState
    main_window = QMainWindow()
    synth_ui = SynthUI(SynthState())
    main_window.setCentralWidget(synth_ui)
    main_window.show()
    sys.exit(app.exec())