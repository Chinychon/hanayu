import sys
import collections
from PySide6.QtWidgets import QWidget, QVBoxLayout, QApplication
from PySide6.QtCore import Slot, QTimer
import pyqtgraph as pg
import numpy as np
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class OscilloscopeWidget(QWidget):
    def __init__(self, display_buffer, parent=None):
        super().__init__(parent)
        self.display_buffer = display_buffer
        
        # Enhanced slow-mo parameters
        self.decay_factor = 0.98    # Slower decay (closer to 1 = longer persistence)
        self.smoothing_window = 5    # Larger smoothing window
        self.frame_blend = 0.3       # How much new data blends with old (0-1)
        self.max_persistence = 3.0   # Max seconds of persistence
        
        # Setup Plotting Widget
        self.plot_widget = pg.PlotWidget()
        self.plot_widget.setAxisItems({
            'bottom': pg.AxisItem(orientation='bottom', showValues=False),
            'left': pg.AxisItem(orientation='left', showValues=False)
        })
        self.plot_widget.setYRange(-1.2, 1.2)
        self.plot_widget.setXRange(0, self.display_buffer)
        self.plot_widget.setBackground((10, 10, 20))  # Darker background
        self.plot_widget.setAntialiasing(True)

        # Main waveform curve with enhanced visuals
        self.plot_curve = self.plot_widget.plot(
            np.zeros(self.display_buffer),
            pen=pg.mkPen(color=(255, 255, 100), width=2.5, style=pg.QtCore.Qt.SolidLine),
            antialias=True
        )
        
        # Data buffers for slow-mo effect
        self.current_wave = np.zeros(self.display_buffer)
        self.history_buffer = collections.deque(maxlen=int(self.max_persistence * 60))  # 60FPS * seconds
        self.audio_data_queue = collections.deque(maxlen=15)  # Larger input buffer
        
        # Animation timer (slower refresh for more persistence)
        self.animation_timer = QTimer(self)
        self.animation_timer.timeout.connect(self._animate_waveform)
        self.animation_timer.start(20)  # 50 FPS (slower than realtime)

        layout = QVBoxLayout()
        layout.addWidget(self.plot_widget)
        self.setLayout(layout)

    @Slot(np.ndarray)
    def update_plot(self, audio_data):
        if audio_data is not None and len(audio_data) > 0:
            self.audio_data_queue.append(audio_data)

    def _animate_waveform(self):
        # Process new data with blending
        if self.audio_data_queue:
            audio_data = self.audio_data_queue.popleft()
            y = audio_data[:, 0] if audio_data.ndim == 2 else audio_data
            
            # Enhanced smoothing
            if self.smoothing_window > 1:
                y = np.convolve(y, np.hanning(self.smoothing_window), 'same')
            
            # Normalize and blend with previous frame
            max_val = max(np.max(np.abs(y)), 1e-6)
            y_normalized = y / max_val
            new_wave = y_normalized[-self.display_buffer:] if len(y_normalized) > self.display_buffer else y_normalized
            self.current_wave = self.frame_blend * new_wave + (1-self.frame_blend) * self.current_wave
            self.history_buffer.append(self.current_wave.copy())
        
        # Create persistence effect by averaging recent history
        if len(self.history_buffer) > 0:
            persistent_wave = np.mean(self.history_buffer, axis=0)
            self.plot_curve.setData(persistent_wave)
            
            # Very gradual decay when no new data
            if not self.audio_data_queue and len(self.history_buffer) > 1:
                self.history_buffer.popleft()

class WaveGenerator:
    def __init__(self):
        self.phase = 0
        
    def generate_wave(self, display_buffer):
        t = np.linspace(0, 2*np.pi, display_buffer)
        self.phase += 0.1
        wave = (0.6 * np.sin(5*t + self.phase) + 
               0.3 * np.sin(15*t + 1.5*self.phase) * np.random.rand())
        return wave.astype(np.float32)

if __name__ == '__main__':
    app = QApplication(sys.argv)
    oscilloscope = OscilloscopeWidget(display_buffer=512)
    oscilloscope.setWindowTitle("Ultra Slow-Mo Oscilloscope")
    oscilloscope.resize(800, 400)
    oscilloscope.show()

    # Test with wave generator
    wave_gen = WaveGenerator()
    test_timer = QTimer()
    test_timer.timeout.connect(
        lambda: oscilloscope.update_plot(wave_gen.generate_wave(512))
    )
    test_timer.start(30)
    
    sys.exit(app.exec())