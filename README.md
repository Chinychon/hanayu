# Hanayu Synthesizer

Hanayu is a polyphonic software synthesizer built with Python. It features a dual-oscillator architecture, dual filters, advanced modulation matrix, and comprehensive envelope/LFO system, all optimized for real-time performance using Numba.

## Features

- **Polyphonic Synthesizer Engine:** Up to 32 voices of polyphony.
- **Dual Oscillators:**
  - **Oscillator 1:** 2D wavetable morphing with X/Y pad control
  - **Oscillator 2:** 1D wavetable morphing between two waveforms
  - **AM/FM Modulation:** Oscillator 2 can be amplitude and frequency modulated by Oscillator 1
  - **Individual Detune:** Each oscillator has independent detune control (-50 to +50 cents)
  - **Sub-oscillator:** Additional sub-oscillator for Oscillator 1
- **Dual Filter System:**
  - **Filter 1 & Filter 2:** Independent state-variable filters
  - **Routing Modes:** Series or parallel filter processing
  - **Filter Types:** Low Pass, High Pass, and Band Pass modes
  - **Adjustable Parameters:** Cutoff and resonance for each filter
- **Advanced Modulation System:**
  - **3 LFOs:** Independent low-frequency oscillators with multiple waveforms
  - **3 ADSR Envelopes:** Morph envelopes (ADSR1, ADSR2) + main amplitude envelope
  - **Modulation Matrix:** 6x15 table allowing any source to modulate any target
  - **Modulation Targets:**
    - Oscillator morph parameters (X/Y, morph)
    - Oscillator gains and detune
    - Filter cutoff and resonance
    - AM/FM modulation amounts
    - LFO rates (nested modulation)
- **Global Unison System:**
  - Up to 16 unison voices
  - Detune and spread controls
  - Stereo width adjustment
- **Real-time Oscilloscope:** To visualize the output waveform
- **MIDI Input Support:** Play notes using any standard MIDI controller
- **Modern UI:** Built with PySide6 with tabbed interface and comprehensive controls

## Getting Started

### Prerequisites

Compatible with Python 3.10+.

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

Make sure you have a MIDI device connected to your computer to play notes. The application will automatically detect and use the first available MIDI port.

## Modulation Matrix

The modulation matrix provides 6 sources × 15 targets for comprehensive sound design:

**Sources:**
- LFO1, LFO2, LFO3
- ADSR1, ADSR2 (morph envelopes)
- AMP ADSR (main amplitude envelope)

**Targets:**
- Oscillator morph parameters (X/Y, morph)
- Oscillator gains and detune
- Filter cutoff and resonance (both filters)
- AM/FM modulation amounts
- LFO rates (for nested modulation)

Each modulation route can be enabled/disabled and the amount adjusted from -100 to +100.

## Technologies Used

- **Python:** The core programming language
- **PySide6:** For the graphical user interface
- **Numba:** To JIT-compile and accelerate critical audio processing functions
- **NumPy:** For numerical operations and audio buffer management
- **sounddevice:** For real-time audio input and output
- **mido + rtmidi:** For MIDI input handling
- **pyqtgraph:** For real-time oscilloscope visualization
- **Pydantic:** For data validation and state management
