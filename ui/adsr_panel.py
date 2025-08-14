import customtkinter as ctk
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np
from ui import theme

class ADSRPanel(ctk.CTkFrame):
    def __init__(self, master, state, **kwargs):
        super().__init__(master, **kwargs)
        self.state = state

        self.grid_columnconfigure(0, weight=3)
        self.grid_columnconfigure(1, weight=2)

        sliders_frame = ctk.CTkFrame(self, fg_color="transparent")
        sliders_frame.grid(row=0, column=0, padx=theme.PADDING, pady=theme.PADDING, sticky="nsew")
        
        self.adsr_vars = {
            'attack_s': ctk.DoubleVar(value=self.state.adsr.attack_s),
            'decay_s': ctk.DoubleVar(value=self.state.adsr.decay_s),
            'sustain_level': ctk.DoubleVar(value=self.state.adsr.sustain_level),
            'release_s': ctk.DoubleVar(value=self.state.adsr.release_s)
        }
        
        adsr_sliders = {
            "Attack": {"param": "attack_s", "range": (0.0, 2.0)},
            "Decay": {"param": "decay_s", "range": (0.0, 2.0)},
            "Sustain": {"param": "sustain_level", "range": (0.0, 1.0)},
            "Release": {"param": "release_s", "range": (0.0, 5.0)}
        }

        for name, props in adsr_sliders.items():
            param_key = props["param"]
            slider_frame = ctk.CTkFrame(sliders_frame)
            slider_frame.pack(side="left", fill="x", expand=True, padx=5, pady=5)
            ctk.CTkLabel(slider_frame, text=name, font=theme.LABEL_FONT).pack()
            slider = ctk.CTkSlider(
                slider_frame, from_=props["range"][0], to=props["range"][1],
                variable=self.adsr_vars[param_key],
                command=lambda val, p=param_key: self.update_adsr(p, val)
            )
            slider.pack(fill="x", expand=True, padx=theme.PADDING)

        plot_frame = ctk.CTkFrame(self, corner_radius=0)
        plot_frame.grid(row=0, column=1, padx=theme.PADDING, pady=theme.PADDING, sticky="nsew")
        
        self.env_fig = Figure(figsize=(3, 2), dpi=100)
        self.env_ax = self.env_fig.add_subplot(111)
        self.env_canvas = FigureCanvasTkAgg(self.env_fig, master=plot_frame)
        self.env_canvas.get_tk_widget().pack(fill="both", expand=True)
        self.plot_envelope()

    def update_adsr(self, param, value):
        self.state.update_adsr(param, value)
        self.plot_envelope()

    def plot_envelope(self):
        a = self.adsr_vars['attack_s'].get()
        d = self.adsr_vars['decay_s'].get()
        s = self.adsr_vars['sustain_level'].get()
        r = self.adsr_vars['release_s'].get()

        total_time = a + d + 1.0 + r
        sample_rate = 200
        total_samples = int(total_time * sample_rate)
        
        attack_samples = int(a * sample_rate)
        decay_samples = int(d * sample_rate)
        sustain_samples = int(1.0 * sample_rate)
        release_samples = int(r * sample_rate)

        env = np.zeros(total_samples)
        if attack_samples > 0: env[:attack_samples] = np.linspace(0, 1, attack_samples)
        if decay_samples > 0: env[attack_samples:attack_samples+decay_samples] = np.linspace(1, s, decay_samples)
        env[attack_samples+decay_samples:attack_samples+decay_samples+sustain_samples] = s
        if release_samples > 0: env[attack_samples+decay_samples+sustain_samples:] = np.linspace(s, 0, release_samples)

        toplevel = self.winfo_toplevel()
        bg_color_tuple = toplevel.cget("fg_color")
        current_bg_color = toplevel._apply_appearance_mode(bg_color_tuple)
        bg_color_rgb = self.winfo_rgb(current_bg_color)
        bg_color_normalized = tuple(c / 65535 for c in bg_color_rgb)
        
        self.env_fig.patch.set_facecolor(bg_color_normalized)
        self.env_ax.clear()
        self.env_ax.set_facecolor(theme.BACKGROUND)
        self.env_ax.plot(env, color=theme.PRIMARY)
        self.env_ax.set_xticks([]); self.env_ax.set_yticks([])
        for spine in self.env_ax.spines.values(): spine.set_visible(False)
        self.env_fig.tight_layout(pad=0.5)
        self.env_canvas.draw()