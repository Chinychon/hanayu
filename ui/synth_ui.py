import sys
import pyqtgraph as pg
import numpy as np
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                               QGroupBox, QDial, QLabel, QComboBox, QCheckBox, QSlider,
                               QPushButton, QFrame, QScrollArea, QGridLayout, QSpinBox,
                               QDoubleSpinBox, QTabWidget)
from PySide6.QtCore import Qt, QPointF, QMimeData, QSize
from PySide6.QtGui import QColor, QPainter, QBrush, QPen, QDrag, QPixmap
from constants import FILTER_TYPES, LfoWaveform
from audio.wavetables import wavetable_store
from state import ModulationSource, ModulationTarget

class ModulationMatrixWidget(QGroupBox):
    """Table-based modulation matrix interface"""
    def __init__(self, synth_state):
        super().__init__("Modulation Matrix")
        self.synth_state = synth_state
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(5)
        
        # Create table layout
        self.table_layout = QGridLayout()
        self.table_layout.setSpacing(2)
        
        # Sources and targets
        self.sources = list(ModulationSource.__args__)
        self.targets = list(ModulationTarget.__args__)
        
        # Create header row (targets)
        for i, target in enumerate(self.targets):
            label = QLabel(target.replace('_', ' ').title())
            label.setAlignment(Qt.AlignCenter)
            label.setStyleSheet("""
                QLabel {
                    background-color: #4a5568;
                    color: white;
                    font-weight: bold;
                    font-size: 9px;
                    padding: 4px;
                    border: 1px solid #2d3748;
                }
            """)
            self.table_layout.addWidget(label, 0, i + 1)
        
        # Create source column (sources)
        for i, source in enumerate(self.sources):
            label = QLabel(source.replace('_', ' ').title())
            label.setAlignment(Qt.AlignCenter)
            label.setStyleSheet("""
                QLabel {
                    background-color: #4a5568;
                    color: white;
                    font-weight: bold;
                    font-size: 9px;
                    padding: 4px;
                    border: 1px solid #2d3748;
                }
            """)
            self.table_layout.addWidget(label, i + 1, 0)
        
        # Create modulation amount cells
        self.modulation_cells = {}
        for i, source in enumerate(self.sources):
            for j, target in enumerate(self.targets):
                cell = ModulationCell(source, target, self.synth_state)
                self.table_layout.addWidget(cell, i + 1, j + 1)
                self.modulation_cells[(source, target)] = cell
        
        layout.addLayout(self.table_layout)
        
        # Update all cells to show current modulation values
        self.update_all_cells()
    
    def update_all_cells(self):
        """Update all modulation cells to reflect current state"""
        for (source, target), cell in self.modulation_cells.items():
            # Find existing route
            route = None
            for r in self.synth_state.modulation_matrix:
                if r.source == source and r.target == target:
                    route = r
                    break
            
            if route:
                cell.set_amount(route.amount, route.enabled)
            else:
                # Check if there's a default modulation from the source
                if source.startswith('lfo'):
                    lfo_num = source[-1]
                    lfo_state = getattr(self.synth_state, f"lfo{lfo_num}")
                    # Convert mod_amount (0-1) to matrix range (-100 to +100)
                    default_amount = lfo_state.mod_amount * 100.0 if lfo_state.enabled else 0.0
                    cell.set_amount(default_amount, False)
                elif source.startswith('adsr'):
                    adsr_num = source[-1]
                    # Handle adsr1, adsr2, and amp_adsr
                    if adsr_num in ['1', '2']:
                        adsr_state = getattr(self.synth_state, f"adsr{adsr_num}")
                        default_amount = adsr_state.amount if adsr_state.enabled else 0.0
                        cell.set_amount(default_amount, False)
                    elif source == 'amp_adsr':
                        # Use the main adsr state for amp_adsr
                        default_amount = self.synth_state.adsr.amount if self.synth_state.adsr.enabled else 0.0
                        cell.set_amount(default_amount, False)
                    else:
                        cell.set_amount(0.0, False)


class ModulationCell(QWidget):
    """Individual cell in the modulation matrix table"""
    def __init__(self, source, target, synth_state):
        super().__init__()
        self.source = source
        self.target = target
        self.synth_state = synth_state
        
        self.setFixedSize(60, 40)
        self.setStyleSheet("""
            QWidget {
                background-color: #2d3748;
                border: 1px solid #4a5568;
            }
        """)
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(1)
        
        # Amount slider
        self.amount_slider = QSlider(Qt.Horizontal)
        self.amount_slider.setRange(-100, 100)
        self.amount_slider.setValue(0)
        self.amount_slider.setMaximumHeight(16)
        self.amount_slider.valueChanged.connect(self.amount_changed)
        self.amount_slider.setStyleSheet("""
            QSlider::groove:horizontal {
                border: 1px solid #4a5568;
                height: 4px;
                background: #2d3748;
                border-radius: 2px;
            }
            QSlider::handle:horizontal {
                background: #61afef;
                border: 1px solid #4a5568;
                width: 8px;
                margin: -2px 0;
                border-radius: 4px;
            }
            QSlider::sub-page:horizontal {
                background: #61afef;
                border-radius: 2px;
            }
        """)
        layout.addWidget(self.amount_slider)
        
        # Enable checkbox
        self.enable_checkbox = QCheckBox()
        self.enable_checkbox.setMaximumSize(12, 12)
        self.enable_checkbox.stateChanged.connect(self.enable_changed)
        self.enable_checkbox.setStyleSheet("""
            QCheckBox {
                spacing: 0px;
            }
            QCheckBox::indicator {
                width: 10px;
                height: 10px;
                border: 1px solid #4a5568;
                background: #2d3748;
            }
            QCheckBox::indicator:checked {
                background: #38a169;
            }
        """)
        layout.addWidget(self.enable_checkbox, alignment=Qt.AlignCenter)
        
        # Initialize with no modulation
        self.set_amount(0.0, False)
    
    def set_amount(self, amount, enabled):
        """Set the modulation amount and enabled state"""
        self.amount_slider.setValue(int(amount))  # amount is already in -100 to +100 range
        self.enable_checkbox.setChecked(enabled)
        self._update_route()
    
    def amount_changed(self, value):
        """Handle amount slider change"""
        if self.enable_checkbox.isChecked():
            self._update_route()
    
    def enable_changed(self, state):
        """Handle enable checkbox change"""
        self._update_route()
    
    def _update_route(self):
        """Update or create the modulation route"""
        amount = self.amount_slider.value()  # Keep as -100 to +100 range
        enabled = self.enable_checkbox.isChecked()
        
        # Find existing route
        existing_route = None
        for route in self.synth_state.modulation_matrix:
            if route.source == self.source and route.target == self.target:
                existing_route = route
                break
        
        if existing_route:
            # Update existing route by removing and recreating
            self.synth_state.modulation_matrix.remove(existing_route)
            if enabled:
                self.synth_state.add_modulation_route(self.source, self.target, amount)
                # Sync the source amount with the route amount
                self._sync_source_amount(amount)
        elif enabled:
            # Create new route
            self.synth_state.add_modulation_route(self.source, self.target, amount)
            # Sync the source amount with the route amount
            self._sync_source_amount(amount)
        # If not enabled and no existing route, do nothing
    
    def _sync_source_amount(self, amount):
        """Sync the source LFO/ADSR amount with the route amount"""
        if self.source.startswith('lfo'):
            lfo_num = self.source[-1]
            lfo_state = getattr(self.synth_state, f"lfo{lfo_num}")
            # Convert from -100 to +100 range to 0 to 1 range for mod_amount
            mod_amount = max(0.0, min(1.0, abs(amount) / 100.0))
            lfo_state.mod_amount = mod_amount
        elif self.source.startswith('adsr'):
            adsr_num = self.source[-1]
            # Only handle adsr1 and adsr2
            if adsr_num in ['1', '2']:
                adsr_state = getattr(self.synth_state, f"adsr{adsr_num}")
                adsr_state.amount = amount

class GlobalUnisonWidget(QGroupBox):
    """Global unison controls"""
    def __init__(self, synth_state):
        super().__init__("Global Unison")
        self.synth_state = synth_state
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(3)
        
        # Enable checkbox
        self.enabled_checkbox = QCheckBox("Enabled")
        self.enabled_checkbox.setChecked(self.synth_state.global_unison.enabled)
        self.enabled_checkbox.stateChanged.connect(self.update_enabled)
        self.enabled_checkbox.setStyleSheet("font-size: 10px;")
        layout.addWidget(self.enabled_checkbox)
        
        # Controls grid - more compact
        controls_layout = QGridLayout()
        controls_layout.setSpacing(3)
        
        # Voices
        voices_label = QLabel("Voices:")
        voices_label.setStyleSheet("font-size: 9px;")
        self.voices_spin = QSpinBox()
        self.voices_spin.setRange(2, 16)
        self.voices_spin.setValue(self.synth_state.global_unison.voices)
        self.voices_spin.valueChanged.connect(self.update_voices)
        self.voices_spin.setMaximumHeight(20)
        controls_layout.addWidget(voices_label, 0, 0)
        controls_layout.addWidget(self.voices_spin, 0, 1)
        
        # Detune
        detune_label = QLabel("Detune:")
        detune_label.setStyleSheet("font-size: 9px;")
        self.detune_spin = QSpinBox()
        self.detune_spin.setRange(-50, 50)
        self.detune_spin.setValue(int(self.synth_state.global_unison.detune_cents))
        self.detune_spin.valueChanged.connect(self.update_detune)
        self.detune_spin.setMaximumHeight(20)
        controls_layout.addWidget(detune_label, 1, 0)
        controls_layout.addWidget(self.detune_spin, 1, 1)
        
        # Spread
        spread_label = QLabel("Spread:")
        spread_label.setStyleSheet("font-size: 9px;")
        self.spread_spin = QSpinBox()
        self.spread_spin.setRange(0, 100)
        self.spread_spin.setValue(int(self.synth_state.global_unison.spread_cents))
        self.spread_spin.valueChanged.connect(self.update_spread)
        self.spread_spin.setMaximumHeight(20)
        controls_layout.addWidget(spread_label, 2, 0)
        controls_layout.addWidget(self.spread_spin, 2, 1)
        
        # Stereo width
        width_label = QLabel("Width:")
        width_label.setStyleSheet("font-size: 9px;")
        self.width_spin = QDoubleSpinBox()
        self.width_spin.setRange(0.0, 1.0)
        self.width_spin.setSingleStep(0.1)
        self.width_spin.setValue(self.synth_state.global_unison.stereo_width)
        self.width_spin.valueChanged.connect(self.update_stereo_width)
        self.width_spin.setMaximumHeight(20)
        controls_layout.addWidget(width_label, 3, 0)
        controls_layout.addWidget(self.width_spin, 3, 1)
        
        layout.addLayout(controls_layout)
    
    def update_enabled(self, state):
        self.synth_state.update_global_unison('enabled', bool(state))
    
    def update_voices(self, value):
        self.synth_state.update_global_unison('voices', value)
    
    def update_detune(self, value):
        self.synth_state.update_global_unison('detune_cents', value)
    
    def update_spread(self, value):
        self.synth_state.update_global_unison('spread_cents', value)
    
    def update_stereo_width(self, value):
        self.synth_state.update_global_unison('stereo_width', value)

class NewMorphEnvelopesWidget(QGroupBox):
    """Widget for the new morph envelopes"""
    def __init__(self, synth_state):
        super().__init__("Envelopes")
        self.synth_state = synth_state
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(3)
        
        # Create tabs for different envelopes
        tabs = QTabWidget()
        tabs.setMaximumHeight(300)  # Increased from 200 to accommodate ADSR controls
        
        # AMP envelope tab (main amplitude envelope)
        amp_tab = QWidget()
        amp_layout = QVBoxLayout(amp_tab)
        amp_layout.setContentsMargins(2, 2, 2, 2)
        amp_layout.setSpacing(2)
        self.amp_adsr = ADSRWidget("AMP", self.synth_state,
                                   self.synth_state.adsr,
                                   self.synth_state.update_adsr)
        amp_layout.addWidget(self.amp_adsr)
        
        # Add amount knob for AMP ADSR modulation
        amp_amount_layout = QHBoxLayout()
        amp_amount_layout.addWidget(QLabel("Mod Amount:"))
        self.amp_amount_dial = DialWidget("Mod Amount", int(self.synth_state.adsr.amount), -100, 100, 
                                         lambda v: self.synth_state.update_adsr('amount', v), 
                                         formatter=lambda v: f"{v}")
        amp_amount_layout.addWidget(self.amp_amount_dial)
        amp_layout.addLayout(amp_amount_layout)
        
        tabs.addTab(amp_tab, "AMP")
        
        # ADSR1 tab
        adsr1_tab = QWidget()
        adsr1_layout = QVBoxLayout(adsr1_tab)
        adsr1_layout.setContentsMargins(2, 2, 2, 2)
        adsr1_layout.setSpacing(2)
        self.adsr1_widget = ADSRWidget("ADSR1", self.synth_state,
                                       self.synth_state.adsr1,
                                       self.synth_state.update_adsr1)
        adsr1_layout.addWidget(self.adsr1_widget)
        
        # Add amount knob for ADSR1
        adsr1_amount_layout = QHBoxLayout()
        adsr1_amount_layout.addWidget(QLabel("Amount:"))
        self.adsr1_amount_dial = DialWidget("Amount", int(self.synth_state.adsr1.amount), -100, 100, 
                                           lambda v: self.synth_state.update_adsr1('amount', v), 
                                           formatter=lambda v: f"{v}")
        adsr1_amount_layout.addWidget(self.adsr1_amount_dial)
        adsr1_layout.addLayout(adsr1_amount_layout)
        
        tabs.addTab(adsr1_tab, "ADSR1")
        
        # ADSR2 tab
        adsr2_tab = QWidget()
        adsr2_layout = QVBoxLayout(adsr2_tab)
        adsr2_layout.setContentsMargins(2, 2, 2, 2)
        adsr2_layout.setSpacing(2)
        self.adsr2_widget = ADSRWidget("ADSR2", self.synth_state,
                                       self.synth_state.adsr2,
                                       self.synth_state.update_adsr2)
        adsr2_layout.addWidget(self.adsr2_widget)
        
        # Add amount knob for ADSR2
        adsr2_amount_layout = QHBoxLayout()
        adsr2_amount_layout.addWidget(QLabel("Amount:"))
        self.adsr2_amount_dial = DialWidget("Amount", int(self.synth_state.adsr2.amount), -100, 100, 
                                           lambda v: self.synth_state.update_adsr2('amount', v), 
                                           formatter=lambda v: f"{v}")
        adsr2_amount_layout.addWidget(self.adsr2_amount_dial)
        adsr2_layout.addLayout(adsr2_amount_layout)
        
        tabs.addTab(adsr2_tab, "ADSR2")
        
        layout.addWidget(tabs)

class XYPad(QWidget):
    def __init__(self, synth_state):
        super().__init__()
        self.synth_state = synth_state
        self.setMinimumSize(120, 120)  # Reduced from 150x150
        self.setMaximumSize(120, 120)  # Added maximum size constraint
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
        self.layout = QVBoxLayout(self)
        self.layout.setContentsMargins(2, 2, 2, 2)  # Reduced margins
        self.layout.setSpacing(2)  # Reduced spacing
        
        self.label = QLabel(name)
        self.label.setAlignment(Qt.AlignCenter)
        self.label.setStyleSheet("font-size: 10px;")  # Smaller font
        self.layout.addWidget(self.label)
        
        self.dial = QDial()
        self.dial.setRange(min_val, max_val)
        self.dial.setValue(value)
        self.dial.setNotchesVisible(True)
        self.dial.valueChanged.connect(self.value_changed)
        self.dial.setMaximumSize(50, 50)  # Smaller dial size
        self.layout.addWidget(self.dial)
        
        self.value_label = QLabel(self.formatter(value))
        self.value_label.setAlignment(Qt.AlignCenter)
        self.value_label.setStyleSheet("font-size: 9px;")  # Smaller font
        self.layout.addWidget(self.value_label)
        
    def value_changed(self, value): 
        self.value_label.setText(self.formatter(value))
        self.update_func(value)

class Oscillator1Widget(QGroupBox):
    def __init__(self, synth_state):
        super().__init__("Oscillator 1")
        self.synth_state = synth_state
        osc_state = self.synth_state.osc1
        
        self.layout = QHBoxLayout(self)
        self.layout.setContentsMargins(5, 5, 5, 5)
        self.layout.setSpacing(5)
        
        left_column = QVBoxLayout()
        left_column.setContentsMargins(2, 2, 2, 2)
        left_column.setSpacing(3)
        
        self.enabled_checkbox = QCheckBox("Enabled")
        self.enabled_checkbox.setChecked(osc_state.enabled)
        self.enabled_checkbox.stateChanged.connect(lambda v: self.synth_state.update_osc_param(1, 'enabled', bool(v)))
        left_column.addWidget(self.enabled_checkbox)
        
        self.xy_pad = XYPad(self.synth_state)
        left_column.addWidget(self.xy_pad)
        self.layout.addLayout(left_column)
        
        right_column = QVBoxLayout()
        right_column.setContentsMargins(2, 2, 2, 2)
        right_column.setSpacing(3)
        
        self.gain_dial = DialWidget("Gain", int(osc_state.gain * 100), 0, 100, lambda v: self.synth_state.update_osc_param(1, 'gain', v / 100.0), formatter=lambda v: f"{v/100.0:.2f}")
        right_column.addWidget(self.gain_dial)

        self.detune_dial = DialWidget("Detune", int(osc_state.detune_cents), -50, 50, lambda v: self.synth_state.update_osc_param(1, 'detune_cents', v))
        right_column.addWidget(self.detune_dial)
        
        self.sub_osc_enabled_checkbox = QCheckBox("Sub Osc")
        self.sub_osc_enabled_checkbox.setChecked(osc_state.sub_osc_enabled)
        self.sub_osc_enabled_checkbox.stateChanged.connect(lambda v: self.synth_state.update_osc_param(1, 'sub_osc_enabled', bool(v)))
        right_column.addWidget(self.sub_osc_enabled_checkbox)
        
        self.sub_gain_dial = DialWidget("Sub Gain", int(osc_state.sub_osc_gain * 100), 0, 100, lambda v: self.synth_state.update_osc_param(1, 'sub_osc_gain', v / 100.0), formatter=lambda v: f"{v/100.0:.2f}")
        right_column.addWidget(self.sub_gain_dial)
        
        self.layout.addLayout(right_column)

class Oscillator2Widget(QGroupBox):
    def __init__(self, synth_state):
        super().__init__("Oscillator 2")
        self.synth_state = synth_state
        osc_state = self.synth_state.osc2
        
        self.layout = QHBoxLayout(self)
        self.layout.setContentsMargins(5, 5, 5, 5)
        self.layout.setSpacing(5)
        
        left_column = QVBoxLayout()
        left_column.setContentsMargins(2, 2, 2, 2)
        left_column.setSpacing(3)
        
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
        
        self.morph_dial = DialWidget("Morph A->B", int(osc_state.morph * 100), 0, 100, lambda v: self.synth_state.update_osc_param(2, 'morph', v / 100.0), formatter=lambda v: f"{v/100.0:.2f}")
        left_column.addWidget(self.morph_dial)
        self.layout.addLayout(left_column)
        
        middle_column = QVBoxLayout()
        middle_column.setContentsMargins(2, 2, 2, 2)
        middle_column.setSpacing(3)
        
        self.gain_dial = DialWidget("Gain", int(osc_state.gain * 100), 0, 100, lambda v: self.synth_state.update_osc_param(2, 'gain', v / 100.0), formatter=lambda v: f"{v/100.0:.2f}")
        middle_column.addWidget(self.gain_dial)
        
        self.detune_dial = DialWidget("Detune", int(osc_state.detune_cents), -50, 50, lambda v: self.synth_state.update_osc_param(2, 'detune_cents', v))
        middle_column.addWidget(self.detune_dial)
        
        self.am_from_osc1_dial = DialWidget("AM from OSC1", int(osc_state.am_from_osc1 * 100), 0, 100, lambda v: self.synth_state.update_osc_param(2, 'am_from_osc1', v / 100.0), formatter=lambda v: f"{v/100.0:.2f}")
        middle_column.addWidget(self.am_from_osc1_dial)
        
        self.fm_from_osc1_dial = DialWidget("FM from OSC1", int(osc_state.fm_from_osc1 * 100), 0, 100, lambda v: self.synth_state.update_osc_param(2, 'fm_from_osc1', v / 100.0), formatter=lambda v: f"{v/100.0:.2f}")
        middle_column.addWidget(self.fm_from_osc1_dial)
        
        self.layout.addLayout(middle_column)

class ADSRWidget(QGroupBox):
    def __init__(self, title, synth_state, adsr_state, update_func):
        super().__init__(title)
        self.synth_state = synth_state
        self.adsr_state = adsr_state
        self.update_func = update_func
        
        self.layout = QVBoxLayout(self)
        self.layout.setContentsMargins(5, 5, 5, 5)
        self.layout.setSpacing(3)
        
        self.plot_widget = pg.PlotWidget()
        self.plot_widget.setBackground("#2d3748")
        self.plot_widget.setMaximumHeight(100)  # Increased from 60 to give more room
        self.plot_widget.setMinimumHeight(100)  # Increased from 60 to give more room
        self.plot_curve = self.plot_widget.plot(pen=pg.mkPen(color="#63b3ed", width=2))
        self.layout.addWidget(self.plot_widget)
        
        controls_layout = QHBoxLayout()
        controls_layout.setSpacing(5)
        self.attack_dial = DialWidget("A", int(self.adsr_state.attack_s*100), 0, 200, lambda v: self.update('attack_s', v/100.0), formatter=lambda v: f"{v/100.0:.2f}s")
        self.decay_dial = DialWidget("D", int(self.adsr_state.decay_s*100), 0, 200, lambda v: self.update('decay_s', v/100.0), formatter=lambda v: f"{v/100.0:.2f}s")
        self.sustain_dial = DialWidget("S", int(self.adsr_state.sustain_level*100), 0, 100, lambda v: self.update('sustain_level', v/100.0), formatter=lambda v: f"{v/100.0:.2f}")
        self.release_dial = DialWidget("R", int(self.adsr_state.release_s*100), 0, 500, lambda v: self.update('release_s', v/100.0), formatter=lambda v: f"{v/100.0:.2f}s")
        for dial in [self.attack_dial, self.decay_dial, self.sustain_dial, self.release_dial]: controls_layout.addWidget(dial)
        self.layout.addLayout(controls_layout)
        self.update_plot()
    def update(self, param, value): 
        self.update_func(param, value)
        # Refresh the adsr_state reference to get the updated values
        # The SynthState creates new objects when updating, so we need to refresh our reference
        if hasattr(self, 'synth_state'):
            # Use the widget title to determine which ADSR to refresh
            if self.title() == "AMP":
                self.adsr_state = self.synth_state.adsr
            elif self.title() == "ADSR1":
                self.adsr_state = self.synth_state.adsr1
            elif self.title() == "ADSR2":
                self.adsr_state = self.synth_state.adsr2
        self.update_plot()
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

class DualFilterWidget(QGroupBox):
    def __init__(self, synth_state):
        super().__init__("Dual Filters")
        self.synth_state = synth_state
        
        self.layout = QVBoxLayout(self)
        self.layout.setContentsMargins(5, 5, 5, 5)
        self.layout.setSpacing(5)
        
        # Filter routing controls
        routing_row = QHBoxLayout()
        routing_row.addWidget(QLabel("Routing:"))
        self.routing_combo = QComboBox()
        self.routing_combo.addItems(["series", "parallel"])
        self.routing_combo.setCurrentText(self.synth_state.filter_routing.routing_mode)
        self.routing_combo.currentTextChanged.connect(lambda v: self.synth_state.update_filter_routing('routing_mode', v))
        routing_row.addWidget(self.routing_combo)
        
        self.filter1_enabled = QCheckBox("Filter 1")
        self.filter1_enabled.setChecked(self.synth_state.filter_routing.filter1_enabled)
        self.filter1_enabled.stateChanged.connect(lambda v: self.synth_state.update_filter_routing('filter1_enabled', bool(v)))
        routing_row.addWidget(self.filter1_enabled)
        
        self.filter2_enabled = QCheckBox("Filter 2")
        self.filter2_enabled.setChecked(self.synth_state.filter_routing.filter2_enabled)
        self.filter2_enabled.stateChanged.connect(lambda v: self.synth_state.update_filter_routing('filter2_enabled', bool(v)))
        routing_row.addWidget(self.filter2_enabled)
        
        self.layout.addLayout(routing_row)
        
        # Filter 1
        filter1_group = QGroupBox("Filter 1")
        filter1_layout = QHBoxLayout(filter1_group)
        filter1_layout.setContentsMargins(3, 3, 3, 3)
        filter1_layout.setSpacing(3)
        
        left_column = QVBoxLayout()
        self.filter1_enabled_checkbox = QCheckBox("Enabled")
        self.filter1_enabled_checkbox.setChecked(self.synth_state.filter.enabled)
        self.filter1_enabled_checkbox.stateChanged.connect(lambda v: self.synth_state.update_filter('enabled', bool(v)))
        left_column.addWidget(self.filter1_enabled_checkbox)
        
        self.filter1_type_combo = QComboBox()
        self.filter1_type_combo.addItems(FILTER_TYPES)
        self.filter1_type_combo.setCurrentText(self.synth_state.filter.filter_type)
        self.filter1_type_combo.currentTextChanged.connect(lambda v: self.synth_state.update_filter('filter_type', v))
        left_column.addWidget(QLabel("Type:"))
        left_column.addWidget(self.filter1_type_combo)
        filter1_layout.addLayout(left_column)
        
        right_column = QVBoxLayout()
        self.filter1_cutoff_dial = DialWidget("Cutoff", int(np.log10(self.synth_state.filter.cutoff)*100), 130, 430, lambda v: self.synth_state.update_filter('cutoff', 10**(v/100.0)), formatter=lambda v: f"{10**(v/100.0):.0f} Hz")
        self.filter1_resonance_dial = DialWidget("Resonance", int(self.synth_state.filter.resonance*10), 1, 100, lambda v: self.synth_state.update_filter('resonance', v/10.0), formatter=lambda v: f"{v/10.0:.1f}")
        right_column.addWidget(self.filter1_cutoff_dial)
        right_column.addWidget(self.filter1_resonance_dial)
        filter1_layout.addLayout(right_column)
        
        self.layout.addWidget(filter1_group)
        
        # Filter 2
        filter2_group = QGroupBox("Filter 2")
        filter2_layout = QHBoxLayout(filter2_group)
        filter2_layout.setContentsMargins(3, 3, 3, 3)
        filter2_layout.setSpacing(3)
        
        left_column2 = QVBoxLayout()
        self.filter2_enabled_checkbox = QCheckBox("Enabled")
        self.filter2_enabled_checkbox.setChecked(self.synth_state.filter2.enabled)
        self.filter2_enabled_checkbox.stateChanged.connect(lambda v: self.synth_state.update_filter2('enabled', bool(v)))
        left_column2.addWidget(self.filter2_enabled_checkbox)
        
        self.filter2_type_combo = QComboBox()
        self.filter2_type_combo.addItems(FILTER_TYPES)
        self.filter2_type_combo.setCurrentText(self.synth_state.filter2.filter_type)
        self.filter2_type_combo.currentTextChanged.connect(lambda v: self.synth_state.update_filter2('filter_type', v))
        left_column2.addWidget(QLabel("Type:"))
        left_column2.addWidget(self.filter2_type_combo)
        filter2_layout.addLayout(left_column2)
        
        right_column2 = QVBoxLayout()
        self.filter2_cutoff_dial = DialWidget("Cutoff", int(np.log10(self.synth_state.filter2.cutoff)*100), 130, 430, lambda v: self.synth_state.update_filter2('cutoff', 10**(v/100.0)), formatter=lambda v: f"{10**(v/100.0):.0f} Hz")
        self.filter2_resonance_dial = DialWidget("Resonance", int(self.synth_state.filter2.resonance*10), 1, 100, lambda v: self.synth_state.update_filter2('resonance', v/10.0), formatter=lambda v: f"{v/10.0:.1f}")
        right_column2.addWidget(self.filter2_cutoff_dial)
        right_column2.addWidget(self.filter2_resonance_dial)
        filter2_layout.addLayout(right_column2)
        
        self.layout.addWidget(filter2_group)

class LFOWidget(QGroupBox):
    def __init__(self, title, synth_state, lfo_state, update_func):
        super().__init__(title)
        self.synth_state = synth_state
        self.lfo_state = lfo_state
        self.update_func = update_func

        self.layout = QVBoxLayout(self)
        self.layout.setContentsMargins(3, 3, 3, 3)  # Reduced margins
        self.layout.setSpacing(2)  # Reduced spacing
        
        # Enable checkbox and waveform in top row
        top_row = QHBoxLayout()
        top_row.setSpacing(3)
        
        self.enabled_checkbox = QCheckBox("Enabled")
        self.enabled_checkbox.setChecked(self.lfo_state.enabled)
        self.enabled_checkbox.stateChanged.connect(lambda v: self.update_func('enabled', bool(v)))
        self.enabled_checkbox.setStyleSheet("font-size: 9px;")
        top_row.addWidget(self.enabled_checkbox)
        
        self.waveform_combo = QComboBox()
        self.waveform_combo.addItems(LfoWaveform.__args__)
        self.waveform_combo.setCurrentText(self.lfo_state.waveform)
        self.waveform_combo.currentTextChanged.connect(lambda v: self.update_func('waveform', v))
        self.waveform_combo.setMaximumWidth(80)  # Constrain width
        self.waveform_combo.setStyleSheet("font-size: 9px;")
        top_row.addWidget(self.waveform_combo)
        
        self.layout.addLayout(top_row)
        
        # Rate and amount in bottom row
        bottom_row = QHBoxLayout()
        bottom_row.setSpacing(3)
        
        self.rate_dial = DialWidget("Rate", int(self.lfo_state.rate_hz*100), 1, 2000, lambda v: self.update_func('rate_hz', v/100.0), formatter=lambda v: f"{v/100.0:.2f} Hz")
        self.mod_amount_dial = DialWidget("Mod Amount", int(self.lfo_state.mod_amount*100), 0, 100, lambda v: self.update_func('mod_amount', v/100.0), formatter=lambda v: f"{v/100.0:.2f}")
        
        bottom_row.addWidget(self.rate_dial)
        bottom_row.addWidget(self.mod_amount_dial)
        self.layout.addLayout(bottom_row)

class SynthUI(QWidget):
    def __init__(self, synth_state):
        super().__init__(); self.synth_state = synth_state
        # Use a 3-column layout for better horizontal space utilization
        self.layout = QHBoxLayout(self)
        self.layout.setContentsMargins(5, 5, 5, 5)
        self.layout.setSpacing(5)
        
        # Left column - Oscillators
        left_column = QVBoxLayout()
        left_column.setContentsMargins(2, 2, 2, 2)
        left_column.setSpacing(3)
        
        self.osc1 = Oscillator1Widget(self.synth_state)
        self.osc2 = Oscillator2Widget(self.synth_state)
        left_column.addWidget(self.osc1)
        left_column.addWidget(self.osc2)
        
        self.layout.addLayout(left_column)
        
        # Middle column - Envelopes and Filter
        middle_column = QVBoxLayout()
        middle_column.setContentsMargins(2, 2, 2, 2)
        middle_column.setSpacing(3)
        
        # All morph envelopes under tabs
        self.morph_envelopes_tabs = NewMorphEnvelopesWidget(self.synth_state)
        middle_column.addWidget(self.morph_envelopes_tabs)
        
        # Filter
        self.filter = DualFilterWidget(self.synth_state)
        middle_column.addWidget(self.filter)
        
        self.layout.addLayout(middle_column)
        
        # Right column - Master Controls, LFOs, and Modulation Matrix
        right_column = QVBoxLayout()
        right_column.setContentsMargins(2, 2, 2, 2)
        right_column.setSpacing(3)
        
        # Master section with unison controls
        master_group = QGroupBox("Master")
        master_layout = QVBoxLayout(master_group)
        master_layout.setContentsMargins(5, 5, 5, 5)
        master_layout.setSpacing(3)
        
        # Master gain and unison in same row
        master_controls = QHBoxLayout()
        master_controls.setSpacing(5)
        self.master_gain_dial = DialWidget("Gain", int(self.synth_state.master_gain*100), 0, 100, lambda v: setattr(self.synth_state, 'master_gain', v/100.0), formatter=lambda v: f"{v/100.0:.2f}")
        master_controls.addWidget(self.master_gain_dial)
        
        # Global unison controls
        self.global_unison = GlobalUnisonWidget(self.synth_state)
        master_controls.addWidget(self.global_unison)
        
        master_layout.addLayout(master_controls)
        right_column.addWidget(master_group)
        
        # LFOs under tabs
        lfo_tabs = QTabWidget()
        lfo_tabs.setMaximumHeight(200)
        
        # LFO1 tab
        lfo1_tab = QWidget()
        lfo1_layout = QVBoxLayout(lfo1_tab)
        lfo1_layout.setContentsMargins(2, 2, 2, 2)
        lfo1_layout.setSpacing(2)
        self.lfo1 = LFOWidget("LFO 1", self.synth_state, self.synth_state.lfo1, self.synth_state.update_lfo1)
        lfo1_layout.addWidget(self.lfo1)
        lfo_tabs.addTab(lfo1_tab, "LFO 1")
        
        # LFO2 tab
        lfo2_tab = QWidget()
        lfo2_layout = QVBoxLayout(lfo2_tab)
        lfo2_layout.setContentsMargins(2, 2, 2, 2)
        lfo2_layout.setSpacing(2)
        self.lfo2 = LFOWidget("LFO 2", self.synth_state, self.synth_state.lfo2, self.synth_state.update_lfo2)
        lfo2_layout.addWidget(self.lfo2)
        lfo_tabs.addTab(lfo2_tab, "LFO 2")
        
        # LFO3 tab
        lfo3_tab = QWidget()
        lfo3_layout = QVBoxLayout(lfo3_tab)
        lfo3_layout.setContentsMargins(2, 2, 2, 2)
        lfo3_layout.setSpacing(2)
        self.lfo3 = LFOWidget("LFO 3", self.synth_state, self.synth_state.lfo3, self.synth_state.update_lfo3)
        lfo3_layout.addWidget(self.lfo3)
        lfo_tabs.addTab(lfo3_tab, "LFO 3")
        
        right_column.addWidget(lfo_tabs)
        
        # Modulation matrix
        self.modulation_matrix = ModulationMatrixWidget(self.synth_state)
        right_column.addWidget(self.modulation_matrix)
        
        self.layout.addLayout(right_column)

if __name__ == '__main__':
    app = QApplication(sys.argv)
    from state import SynthState
    main_window = QMainWindow()
    main_window.setWindowTitle("Synthesizer")
    
    # Optimize window size for 1920x1080 screens
    main_window.resize(1800, 900)  # Leave some margin for taskbar/window decorations
    main_window.move(60, 90)  # Center the window with some margin
    
    synth_ui = SynthUI(SynthState())
    main_window.setCentralWidget(synth_ui)
    main_window.show()
    sys.exit(app.exec())