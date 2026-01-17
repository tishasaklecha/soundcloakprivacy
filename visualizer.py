# visualizer.py
import io
import numpy as np
import soundfile as sf
import librosa
import librosa.display
import matplotlib.pyplot as plt
import plotly.graph_objs as go

def load_audio(source):
    """
    source: filepath (str) or Streamlit UploadedFile-like (has read()).
    returns: y (np.float32), sr (int)
    """
    if hasattr(source, "read"):
        data, sr = sf.read(io.BytesIO(source.read()), dtype="float32")
    else:
        data, sr = sf.read(source, dtype="float32")
    # if stereo, take mean to mono for visuals
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    return data.astype(np.float32), sr

def waveform_figure(y, sr, title="Waveform"):
    t = np.arange(len(y)) / sr
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t, y=y, mode="lines"))
    fig.update_layout(
        title=title,
        xaxis_title="Time (s)",
        yaxis_title="Amplitude",
        margin=dict(l=10, r=10, t=30, b=20),
        height=250,
    )
    return fig

def mel_spectrogram_figure(y, sr, n_mels=128, n_fft=2048, hop_length=512,
                           title="Mel Spectrogram (dB)"):
    S = librosa.feature.melspectrogram(
        y=y, sr=sr, n_mels=n_mels, n_fft=n_fft, hop_length=hop_length
    )
    S_db = librosa.power_to_db(S, ref=np.max)

    fig, ax = plt.subplots(figsize=(6, 3))
    img = librosa.display.specshow(
        S_db, sr=sr, hop_length=hop_length,
        x_axis="time", y_axis="mel", ax=ax
    )
    ax.set_title(title)
    plt.colorbar(img, ax=ax, format="%+2.0f dB")
    plt.tight_layout()
    return fig

def diff_spectrogram_figure(y_orig, y_pert, sr, n_mels=128, n_fft=2048,
                            hop_length=512, title="Difference Heatmap"):
    S1 = librosa.feature.melspectrogram(
        y=y_orig, sr=sr, n_mels=n_mels, n_fft=n_fft, hop_length=hop_length
    )
    S2 = librosa.feature.melspectrogram(
        y=y_pert, sr=sr, n_mels=n_mels, n_fft=n_fft, hop_length=hop_length
    )
    # magnitude difference
    S_diff = np.abs(S2 - S1)
    S_diff_db = librosa.power_to_db(S_diff + 1e-9, ref=np.max)

    fig, ax = plt.subplots(figsize=(8, 3))
    img = librosa.display.specshow(
        S_diff_db, sr=sr, hop_length=hop_length,
        x_axis="time", y_axis="mel", ax=ax
    )
    ax.set_title(title)
    plt.colorbar(img, ax=ax, format="%+2.0f dB")
    plt.tight_layout()
    return fig

def compare_and_render(st, orig_src, pert_src):
    """
    High-level comparison:
    - Original vs Perturbed waveforms (Plotly)
    - Original vs Perturbed mel spectrograms (matplotlib)
    - Difference heatmap (mel-spec difference)
    """
    y1, sr1 = load_audio(orig_src)
    y2, sr2 = load_audio(pert_src)

    # align lengths for visual diff
    L = min(len(y1), len(y2))
    y1 = y1[:L]
    y2 = y2[:L]

    # Waveforms
    wf1 = waveform_figure(y1, sr1, title="Original — Waveform")
    wf2 = waveform_figure(y2, sr2, title="Perturbed — Waveform")

    # Mel spectrograms
    mel1 = mel_spectrogram_figure(y1, sr1, title="Original — Mel Spectrogram")
    mel2 = mel_spectrogram_figure(y2, sr2, title="Perturbed — Mel Spectrogram")

    # Difference heatmap
    diff_fig = diff_spectrogram_figure(
        y1, y2, sr1, title="Perturbation Difference — Mel Heatmap"
    )

    # Layout in Streamlit
    st.markdown("##### 🔍 Waveform Comparison")
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(wf1, use_container_width=True)
    with col2:
        st.plotly_chart(wf2, use_container_width=True)

    st.markdown("##### 🎨 Mel Spectrograms")
    col3, col4 = st.columns(2)
    with col3:
        st.pyplot(mel1)
    with col4:
        st.pyplot(mel2)

    st.markdown("##### 🌡️ Perturbation Difference Heatmap")
    st.pyplot(diff_fig)
