# Hanayu Synthesizer

Hanayu is a polyphonic software synthesizer built with Python. It features a dual-oscillator architecture, a state-variable filter, and an exponential ADSR envelope, all optimized for real-time performance using Numba.

## Features

- **Polyphonic Synthesizer Engine:** Up to 32 voices of polyphony.
- **Dual Oscillators:**
  - Standard waveforms: Sine, Sawtooth, Square, Triangle.
  - Unison mode with detune and spread controls for a richer sound.
- **State-Variable Filter:**
  - Low Pass, High Pass, and Band Pass modes.
  - Adjustable cutoff and resonance.
- **Exponential ADSR Envelope:** For shaping the amplitude of the sound.
- **Real-time Oscilloscope:** To visualize the output waveform.
- **MIDI Input Support:** Play notes using any standard MIDI controller.
- **Modern UI:** Built with PySide6 and styled with a custom dark theme.

## Getting Started

### Prerequisites

Compatible with Python 3.10.

### Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/Chinychon/hanayu.git
    cd hanayu
    ```

2.  **Create and activate a virtual environment:**
    ```bash
    # For Linux/macOS
    python3 -m venv venv
    source venv/bin/activate

    # For Windows
    python -m venv venv
    .\venv\Scripts\activate
    ```

3.  **Install the required dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

## Usage

Once the dependencies are installed, you can run the synthesizer with the following command:

```bash
python synth.py
```

Makes sure you have a MIDI device connected to your computer to play notes. The application will automatically detect and use the first available MIDI port.

## Technologies Used

- **Python:** The core programming language.
- **PySide6:** For the graphical user interface.
- **Numba:** To JIT-compile and accelerate critical audio processing functions.
- **NumPy:** For numerical operations and audio buffer management.
- **sounddevice:** For real-time audio input and output.
