import sys
from PySide6.QtWidgets import QWidget, QVBoxLayout, QApplication
from PySide6.QtCore import Slot
import pyqtgraph as pg
import numpy as np

class OscilloscopeWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        
        self.plot_widget = pg.PlotWidget()
        self.plot_widget.setAxisItems({
            'bottom': pg.AxisItem(orientation='bottom', showValues=False),
            'left': pg.AxisItem(orientation='left', showValues=False)
        })
        self.plot_widget.setYRange(-1.2, 1.2)
        self.plot_widget.setBackground("#1c1f26")
        self.plot_widget.setAntialiasing(True)

        self.plot_curve = self.plot_widget.plot(
            pen=pg.mkPen(color="#61afef", width=2),
            antialias=True
        )
        
        layout = QVBoxLayout()
        layout.addWidget(self.plot_widget)
        self.setLayout(layout)

    @Slot(np.ndarray)
    def update_plot(self, audio_data):
        if audio_data is not None and len(audio_data) > 0:
            self.plot_curve.setData(audio_data)

if __name__ == '__main__':
    app = QApplication(sys.argv)
    oscilloscope = OscilloscopeWidget()
    oscilloscope.setWindowTitle("Oscilloscope")
    oscilloscope.resize(800, 400)
    
    # Example usage: plot a sine wave
    t = np.linspace(0, 1, 1024)
    data = np.sin(2 * np.pi * 5 * t)
    oscilloscope.update_plot(data)
    
    oscilloscope.show()
    sys.exit(app.exec())