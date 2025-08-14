import customtkinter as ctk
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from ui import theme

class OscillatorPanel(ctk.CTkFrame):
    def __init__(self, master, osc_num, title, state, audio_engine, **kwargs):
        super().__init__(master, **kwargs)
        self.osc_num = osc_num
        self.state = state
        self.audio_engine = audio_engine
        self.osc_state = self.state.osc1 if self.osc_num == 1 else self.state.osc2

        self.grid_columnconfigure(0, weight=1)

        title_frame = ctk.CTkFrame(self, corner_radius=0, fg_color="transparent")
        title_frame.pack(fill="x", padx=theme.PADDING, pady=theme.PADDING)
        
        title_label = ctk.CTkLabel(title_frame, text=title, font=theme.TITLE_FONT)
        title_label.pack(side="left")

        if self.osc_num == 2:
            enable_var = ctk.BooleanVar(value=self.osc_state.enabled)
            enable_switch = ctk.CTkSwitch(
                title_frame, text="", variable=enable_var, onvalue=True, offvalue=False,
                command=lambda: self.state.update_param(2, 'enabled', enable_var.get())
            )
            enable_switch.pack(side="right")

        self._create_waveform_controls()
        self._create_knob_controls()
        self._create_unison_controls()

    def _create_waveform_controls(self):
        waveform_frame = ctk.CTkFrame(self, corner_radius=0)
        waveform_frame.pack(fill="x", padx=theme.PADDING, pady=5)
        ctk.CTkLabel(waveform_frame, text="Waveform:", font=theme.LABEL_FONT).pack(side="left", padx=theme.PADDING)
        
        waveform_var = ctk.StringVar(value=self.osc_state.waveform)
        waveform_menu = ctk.CTkOptionMenu(
            waveform_frame,
            values=["sine", "sawtooth", "square", "triangle"],
            variable=waveform_var,
            command=self.on_waveform_change,
            font=theme.LABEL_FONT, corner_radius=0
        )
        waveform_menu.pack(side="left", padx=theme.PADDING)

        self.fig = Figure(figsize=(5, 1.5), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().pack(pady=theme.PADDING, padx=theme.PADDING, fill="x", expand=True)
        self.plot_waveform()

    def _create_knob_controls(self):
        knob_frame = ctk.CTkFrame(self, fg_color="transparent")
        knob_frame.pack(fill="x", expand=True, padx=5, pady=theme.PADDING)
        knob_frame.grid_columnconfigure((0, 1, 2), weight=1)

        self._create_knob(knob_frame, "Gain", "gain", 0, (0.0, 1.0), self.osc_state.gain)
        self._create_knob(knob_frame, "Detune (Cents)", "detune_cents", 1, (-50, 50), self.osc_state.detune_cents)
        self._create_knob(knob_frame, "Unison Spread", "unison_spread_cents", 2, (0, 50), self.osc_state.unison_spread_cents)

    def _create_knob(self, parent, label, param, col, range_, initial_val):
        frame = ctk.CTkFrame(parent, fg_color="transparent")
        frame.grid(row=0, column=col, padx=5, pady=5, sticky="n")
        
        ctk.CTkLabel(frame, text=label, font=theme.LABEL_FONT).pack(pady=5)
        
        knob_var = ctk.DoubleVar(value=initial_val)
        slider = ctk.CTkSlider(
            frame, from_=range_[0], to=range_[1], variable=knob_var, orientation="vertical",
            command=lambda val, p=param: self.state.update_param(self.osc_num, p, val)
        )
        slider.pack(pady=5)
        
        value_label = ctk.CTkLabel(frame, textvariable=knob_var, font=theme.VALUE_FONT)
        knob_var.trace_add("write", lambda *args, v=knob_var, l=value_label: l.configure(text=f"{v.get():.2f}"))
        value_label.pack(pady=5)

    def _create_unison_controls(self):
        unison_frame = ctk.CTkFrame(self)
        unison_frame.pack(fill="x", padx=theme.PADDING, pady=theme.PADDING)
        ctk.CTkLabel(unison_frame, text="Unison Voices:", font=theme.LABEL_FONT).pack(side="left", padx=theme.PADDING)
        unison_var = ctk.StringVar(value=str(self.osc_state.unison_voices))
        unison_entry = ctk.CTkEntry(unison_frame, textvariable=unison_var, width=40)
        unison_entry.pack(side="left")
        unison_var.trace_add("write", lambda *args, v=unison_var: self.on_unison_change(v))

    def on_waveform_change(self, waveform):
        self.state.update_param(self.osc_num, 'waveform', waveform)
        self.plot_waveform()
        
    def on_unison_change(self, var):
        try:
            val = int(var.get())
            if 0 <= val <= 16:
                self.state.update_param(self.osc_num, 'unison_voices', val)
        except (ValueError, TypeError):
            pass

    def plot_waveform(self):
        table = self.audio_engine.get_waveform_table(self.osc_num)
        
        toplevel = self.winfo_toplevel()
        bg_color_tuple = toplevel.cget("fg_color")
        current_bg_color = toplevel._apply_appearance_mode(bg_color_tuple)
        bg_color_rgb = self.winfo_rgb(current_bg_color)
        bg_color_normalized = tuple(c / 65535 for c in bg_color_rgb)

        self.fig.patch.set_facecolor(bg_color_normalized)
        self.ax.clear()
        self.ax.set_facecolor(theme.BACKGROUND)
        self.ax.plot(table, color=theme.PRIMARY)
        self.ax.set_xticks([]); self.ax.set_yticks([])
        for spine in self.ax.spines.values(): spine.set_visible(False)
        self.fig.tight_layout(pad=0)
        self.canvas.draw()