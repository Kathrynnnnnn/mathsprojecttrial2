
import tkinter as tk
from tkinter import messagebox
import numpy as np
import sounddevice as sd
import matplotlib.pyplot as plt
import queue

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# ==========================================
# SONORA - LIVE FOURIER ANALYSER
# ==========================================

SAMPLE_RATE = 22050
BLOCK_SIZE = 2048
TOP_COMPONENTS = 12

audio_queue = queue.Queue(maxsize=1)

stream = None
running = False

# Recording variables
is_recording = False
recording_chunks = []
saved_recording = None

# ==========================================
# WINDOW
# ==========================================

root = tk.Tk()
root.title("SONORA | Mathematics of Sound")
root.geometry("1100x900")
root.configure(bg="#171722")

# ==========================================
# GRAPH SETUP
# ==========================================

plt.rcParams["font.family"] = "DejaVu Sans"

fig, axes = plt.subplots(3, 1, figsize=(10, 7))
fig.patch.set_facecolor("#171722")

for ax in axes:
    ax.set_facecolor("#222231")
    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")

    for spine in ax.spines.values():
        spine.set_color("#777788")

    ax.grid(alpha=0.2)

line_original, = axes[0].plot(
    [], [], color="green", linewidth=1
)

axes[0].set_title(
    "LIVE MICROPHONE SIGNAL", color="white"
)

axes[0].set_ylabel("Amplitude")

line_sine, = axes[1].plot(
    [], [], color="red", linewidth=1
)

axes[1].set_title(
    "SINE COMPONENTS", color="white"
)

axes[1].set_ylabel("Amplitude")

line_cosine, = axes[2].plot(
    [], [], color="blue", linewidth=1
)

axes[2].set_title(
    "COSINE COMPONENTS", color="white"
)

axes[2].set_ylabel("Amplitude")
axes[2].set_xlabel("Time (seconds)")

fig.tight_layout(pad=2)

canvas = FigureCanvasTkAgg(fig, master=root)

canvas.get_tk_widget().pack(
    fill="both",
    expand=True,
    padx=15,
    pady=10
)

# ==========================================
# MICROPHONE CALLBACK
# ==========================================

def microphone_callback(indata, frames, time_info, status):

    global recording_chunks

    audio_data = indata[:, 0].copy()

    # Save audio while recording
    if is_recording:
        recording_chunks.append(audio_data)

    # Send audio for live analysis
    try:
        audio_queue.put_nowait(audio_data)

    except queue.Full:

        try:
            audio_queue.get_nowait()
        except queue.Empty:
            pass

        try:
            audio_queue.put_nowait(audio_data)
        except queue.Full:
            pass


# ==========================================
# FOURIER ANALYSIS
# ==========================================

def analyse_signal(signal):

    N = len(signal)

    signal = signal - np.mean(signal)

    t = np.arange(N) / SAMPLE_RATE

    window = np.hanning(N)

    windowed_signal = signal * window

    spectrum = np.fft.rfft(windowed_signal)

    frequencies = np.fft.rfftfreq(
        N, d=1 / SAMPLE_RATE
    )

    magnitudes = np.abs(spectrum)

    valid_indices = np.arange(
        1, len(spectrum) - 1
    )

    strongest = valid_indices[
        np.argsort(magnitudes[valid_indices])[-TOP_COMPONENTS:]
    ]

    strongest = strongest[np.argsort(strongest)]

    sine_wave = np.zeros(N)
    cosine_wave = np.zeros(N)

    n = np.arange(N)

    for k in strongest:

        angle = 2 * np.pi * k * n / N

        cosine_amplitude = 2 * spectrum[k].real / N
        sine_amplitude = -2 * spectrum[k].imag / N

        cosine_wave += (
            cosine_amplitude * np.cos(angle)
        )

        sine_wave += (
            sine_amplitude * np.sin(angle)
        )

    return t, signal, sine_wave, cosine_wave, frequencies, magnitudes


# ==========================================
# UPDATE LIVE GRAPHS
# ==========================================

def update_graph():

    global running

    if not running:
        return

    try:

        audio = audio_queue.get_nowait()

        t, original, sine, cosine, frequencies, magnitudes = (
            analyse_signal(audio)
        )

        line_original.set_data(t, original)
        line_sine.set_data(t, sine)
        line_cosine.set_data(t, cosine)

        for ax in axes:
            ax.set_xlim(0, t[-1])
            ax.relim()
            ax.autoscale_view(scalex=False, scaley=True)

        strongest = np.argsort(
            magnitudes[1:-1]
        )[-5:] + 1

        frequency_values = frequencies[strongest]

        frequency_label.config(
            text="DOMINANT FREQUENCIES: "
            + " | ".join(
                f"{f:.1f} Hz" for f in frequency_values[::-1]
            )
        )

        canvas.draw_idle()

    except queue.Empty:
        pass

    root.after(40, update_graph)


# ==========================================
# START MICROPHONE
# ==========================================

def start_microphone():

    global stream, running

    if running:
        return

    try:

        while not audio_queue.empty():
            audio_queue.get_nowait()

        stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            blocksize=BLOCK_SIZE,
            callback=microphone_callback
        )

        stream.start()

        running = True

        status_label.config(
            text="MICROPHONE ACTIVE",
            fg="#54D68B"
        )

        start_button.config(state="disabled")
        stop_button.config(state="normal")

        update_graph()

    except Exception as error:

        messagebox.showerror(
            "Microphone Error", str(error)
        )


# ==========================================
# STOP MICROPHONE
# ==========================================

def stop_microphone():

    global stream, running, is_recording

    if is_recording:
        stop_recording()

    running = False

    if stream is not None:

        stream.stop()
        stream.close()
        stream = None

    status_label.config(
        text="MICROPHONE OFF",
        fg="#F4B5D0"
    )

    start_button.config(state="normal")
    stop_button.config(state="disabled")


# ==========================================
# START RECORDING
# ==========================================

def start_recording():

    global is_recording
    global recording_chunks, saved_recording

    if is_recording:
        return

    # Automatically start microphone if necessary
    if not running:
        start_microphone()

    if not running:
        return

    # Clear previous recording
    recording_chunks = []
    saved_recording = None

    sd.stop()

    is_recording = True

    record_button.config(state="disabled")
    stop_recording_button.config(state="normal")

    replay_button.config(state="disabled")
    delete_button.config(state="disabled")

    recording_status.config(
        text="RECORDING IN PROGRESS...",
        fg="#F08D8D"
    )


# ==========================================
# STOP AND SAVE RECORDING
# ==========================================

def stop_recording():

    global is_recording, saved_recording

    if not is_recording:
        return

    is_recording = False

    if recording_chunks:

        saved_recording = np.concatenate(
            recording_chunks
        )

        duration = len(saved_recording) / SAMPLE_RATE

        recording_status.config(
            text=f"RECORDING SAVED | {duration:.2f} SECONDS",
            fg="#54D68B"
        )

        replay_button.config(state="normal")
        delete_button.config(state="normal")

    else:

        recording_status.config(
            text="NO AUDIO RECORDED",
            fg="#F08D8D"
        )

    record_button.config(state="normal")
    stop_recording_button.config(state="disabled")


# ==========================================
# REPLAY RECORDING
# ==========================================

def replay_recording():

    global saved_recording

    if saved_recording is None:
        return

    if is_recording:
        messagebox.showinfo(
            "Recording Active",
            "Stop recording before replaying."
        )
        return

    try:

        # Stop any previous playback
        sd.stop()

        # Replay saved audio
        sd.play(
            saved_recording,
            samplerate=SAMPLE_RATE
        )

        recording_status.config(
            text="PLAYING SAVED RECORDING...",
            fg="#A8C9F0"
        )

    except Exception as error:

        messagebox.showerror(
            "Playback Error", str(error)
        )


# ==========================================
# DELETE RECORDING
# ==========================================

def delete_recording():

    global saved_recording, recording_chunks

    if is_recording:
        messagebox.showinfo(
            "Recording Active",
            "Stop recording before deleting."
        )
        return

    # Stop playback
    sd.stop()

    # Clear saved audio
    saved_recording = None
    recording_chunks = []

    recording_status.config(
        text="RECORDING DELETED | READY FOR NEW RECORDING",
        fg="#F4B5D0"
    )

    replay_button.config(state="disabled")
    delete_button.config(state="disabled")

    record_button.config(state="normal")


# ==========================================
# INTERFACE
# ==========================================

heading = tk.Label(
    root,
    text="SONORA",
    font=("Arial", 30, "bold"),
    fg="#F4B5D0",
    bg="#171722"
)

heading.pack(pady=(12, 2))

subtitle = tk.Label(
    root,
    text="LIVE SOUND ANALYSIS | FOURIER DECOMPOSITION",
    font=("Arial", 11),
    fg="white",
    bg="#171722"
)

subtitle.pack(pady=4)

# Microphone controls
mic_frame = tk.Frame(root, bg="#171722")
mic_frame.pack(pady=8)

start_button = tk.Button(
    mic_frame,
    text="START LISTENING",
    command=start_microphone,
    bg="#F4B5D0",
    fg="#171722",
    font=("Arial", 10, "bold"),
    padx=15,
    pady=8
)

start_button.pack(side="left", padx=5)

stop_button = tk.Button(
    mic_frame,
    text="STOP LISTENING",
    command=stop_microphone,
    bg="#A8C9F0",
    fg="#171722",
    font=("Arial", 10, "bold"),
    padx=15,
    pady=8,
    state="disabled"
)

stop_button.pack(side="left", padx=5)

status_label = tk.Label(
    root,
    text="MICROPHONE OFF",
    fg="#F4B5D0",
    bg="#171722",
    font=("Arial", 10, "bold")
)

status_label.pack(pady=4)

# ==========================================
# RECORDING STUDIO CONTROLS
# ==========================================

studio_title = tk.Label(
    root,
    text="RECORDING STUDIO",
    font=("Arial", 15, "bold"),
    fg="#F4B5D0",
    bg="#171722"
)

studio_title.pack(pady=(12, 5))

studio_frame = tk.Frame(root, bg="#171722")
studio_frame.pack(pady=5)

record_button = tk.Button(
    studio_frame,
    text="RECORD",
    command=start_recording,
    bg="#453033",
    fg="#F08D8D",
    font=("Arial", 10, "bold"),
    padx=18,
    pady=9
)

record_button.pack(side="left", padx=5)

stop_recording_button = tk.Button(
    studio_frame,
    text="STOP RECORDING",
    command=stop_recording,
    bg="#393044",
    fg="#F4B5D0",
    font=("Arial", 10, "bold"),
    padx=18,
    pady=9,
    state="disabled"
)

stop_recording_button.pack(side="left", padx=5)

replay_button = tk.Button(
    studio_frame,
    text="REPLAY",
    command=replay_recording,
    bg="#27374D",
    fg="#A8C9F0",
    font=("Arial", 10, "bold"),
    padx=18,
    pady=9,
    state="disabled"
)

replay_button.pack(side="left", padx=5)

delete_button = tk.Button(
    studio_frame,
    text="DELETE",
    command=delete_recording,
    bg="#453033",
    fg="#F08D8D",
    font=("Arial", 10, "bold"),
    padx=18,
    pady=9,
    state="disabled"
)

delete_button.pack(side="left", padx=5)

recording_status = tk.Label(
    root,
    text="NO RECORDING | READY",
    fg="white",
    bg="#171722",
    font=("Arial", 10)
)

recording_status.pack(pady=8)

frequency_label = tk.Label(
    root,
    text="Waiting for audio...",
    fg="white",
    bg="#171722",
    font=("Arial", 10)
)

frequency_label.pack(pady=5)


# ==========================================
# CLOSE APPLICATION
# ==========================================

def close_application():

    stop_microphone()
    sd.stop()
    root.destroy()


root.protocol(
    "WM_DELETE_WINDOW",
    close_application
)

root.mainloop()
