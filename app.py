# app.py
import os
import time
import json

import streamlit as st
import sounddevice as sd
import soundfile as sf

from audio_attacks import white_noise, fgsm_attack
from lnng_inference import generate_neural_noise
from asr_and_metrics import evaluate, save_metrics
from research_plots import plot_metrics
from visualizer import compare_and_render

# -------------------------------------------------------------------
# Page configuration & global styling
# -------------------------------------------------------------------
st.set_page_config(
    page_title="SoundCloak — Neural Noise Privacy",
    page_icon="🔊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
        padding: 1rem;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #667eea;
        margin: 0.5rem 0;
    }
    .info-box {
        background-color: #e3f2fd;
        color: #1a1a1a;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #2196f3;
        margin: 1rem 0;
        font-size: 1rem;
        line-height: 1.6;
    }
    .success-box {
        background-color: #e8f5e9;
        color: #1a1a1a;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #4caf50;
        margin: 1rem 0;
        font-size: 1rem;
        line-height: 1.6;
    }
    .warning-box {
        background-color: #fff3e0;
        color: #1a1a1a;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #ff9800;
        margin: 1rem 0;
        font-size: 1rem;
        line-height: 1.6;
    }
    .stButton>button {
        width: 100%;
        border-radius: 0.5rem;
        border: none;
        padding: 0.5rem 1rem;
        font-weight: 600;
        transition: all 0.3s;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
    .section-header {
        font-size: 1.5rem;
        font-weight: 600;
        color: #333;
        margin-top: 2rem;
        margin-bottom: 1rem;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid #667eea;
    }
    </style>
""", unsafe_allow_html=True)

# Ensure folders exist
os.makedirs("data", exist_ok=True)
os.makedirs("results", exist_ok=True)
os.makedirs("models", exist_ok=True)

# -------------------------------------------------------------------
# Sidebar (Control Panel)
# -------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🎛️ Control Panel")
    st.markdown("---")

    st.markdown("### 📊 Attack Method")
    attack = st.radio(
        "Select Privacy Attack",
        ["Neural Noise Generator", "White Noise", "FGSM"],
        help="Choose the method to add privacy-preserving noise to your audio",
        key="attack_method"
    )

    # (Optional) privacy slider – can later be mapped to attack strength
    st.markdown("---")
    st.markdown("### 🔒 Privacy Level")
    privacy_level = st.slider(
        "Adjust desired privacy",
        min_value=0,
        max_value=100,
        value=70,
        step=1,
        help="Higher privacy should correspond to stronger perturbations in future versions."
    )

    st.markdown("---")
    st.markdown("### ℹ️ System Information")

    # Check model availability
    model_exists = os.path.exists("models/lnng_pretrained.pth")
    if model_exists:
        st.success("✅ NNG Model: Available")
        model_size = os.path.getsize("models/lnng_pretrained.pth") / (1024 * 1024)
        st.caption(f"Model size: {model_size:.2f} MB")
    else:
        st.warning("⚠️ NNG Model: Not found")
        st.caption("Train model with: `python train_lnng.py`")

    st.info("🤖 Whisper Model: base (lazy loaded on first evaluation)")

    st.markdown("---")
    st.markdown("### 📁 File Status")
    original_exists = os.path.exists("data/original.wav")
    if original_exists:
        file_size = os.path.getsize("data/original.wav") / 1024
        st.success(f"✅ Original audio: {file_size:.1f} KB")
    else:
        st.warning("⚠️ No audio loaded yet")

    st.markdown("---")
    st.markdown("### 📈 Metrics History")
    if os.path.exists("results/metrics_report.json"):
        try:
            with open("results/metrics_report.json", "r") as f:
                metrics_data = json.load(f)
            st.json(metrics_data)
        except Exception:
            st.caption("No metrics available (parse error).")
    else:
        st.caption("No metrics saved yet")

# -------------------------------------------------------------------
# Main Header
# -------------------------------------------------------------------
st.markdown('<h1 class="main-header">🔊 SoundCloak</h1>', unsafe_allow_html=True)
st.markdown(
    '<p style="text-align: center; font-size: 1.2rem; color: #666; margin-bottom: 1.5rem;">'
    'Neural Noise Voice Privacy System'
    '</p>',
    unsafe_allow_html=True
)

with st.expander("ℹ️ About SoundCloak", expanded=False):
    st.markdown("""
    **SoundCloak** is a privacy-preserving audio system that protects voice recordings from automatic speech recognition (ASR) systems.
    
    **Pipeline:**
    1. Upload or record your audio
    2. Choose an attack (Neural Noise / White Noise / FGSM)
    3. Generate perturbed audio
    4. Visualize waveform + spectrogram + perturbation heatmap
    5. Evaluate privacy vs quality using WER, PESQ, and SNR
    
    **Metrics:**
    - **WER (Word Error Rate)** — Higher ⇒ better privacy (ASR more wrong)
    - **PESQ** — Higher ⇒ better perceptual quality
    - **SNR (dB)** — Higher ⇒ cleaner audio (but lower may mean more privacy)
    """)

# -------------------------------------------------------------------
# 1. Audio Input Section
# -------------------------------------------------------------------
st.markdown('<div class="section-header">🎤 Audio Input</div>', unsafe_allow_html=True)
input_col1, input_col2 = st.columns([2, 1])

with input_col1:
    st.markdown("#### Upload Audio File")
    uploaded = st.file_uploader(
        "Choose a WAV file",
        type=["wav"],
        help="Upload a WAV audio file (16kHz recommended for best results)",
        key="uploader_main"
    )

    if uploaded:
        with open("data/original.wav", "wb") as f:
            f.write(uploaded.getbuffer())
        file_size = len(uploaded.getbuffer()) / 1024
        st.success(f"✅ File uploaded ({file_size:.1f} KB)")

        try:
            audio_data, sr = sf.read("data/original.wav", dtype="float32")
            duration = len(audio_data) / sr
            st.info(f"📊 Audio Info: {duration:.2f}s, {sr} Hz")
        except Exception:
            pass

        st.audio("data/original.wav", format="audio/wav")

with input_col2:
    st.markdown("#### Record Audio")
    duration = st.number_input(
        "Duration (seconds)",
        min_value=1,
        max_value=30,
        value=6,
        step=1,
        help="1–30 seconds"
    )

    if st.button("🎙️ Record", type="primary", use_container_width=True):
        st.info("🎤 Recording... Please speak clearly into your microphone.")
        fs = 16000
        try:
            with st.spinner("Recording in progress..."):
                recording = sd.rec(
                    int(duration * fs), samplerate=fs,
                    channels=1, dtype="float32"
                )
                sd.wait()
                sf.write("data/original.wav", recording, fs)

            st.success("✅ Recording saved!")
            st.audio("data/original.wav", format="audio/wav")
        except Exception as e:
            st.error(f"❌ Recording failed: {e}")

st.markdown("---")

# -------------------------------------------------------------------
# 2. Attack, Generation & Evaluation
# -------------------------------------------------------------------
st.markdown('<div class="section-header">⚙️ Attack, Visualization & Evaluation</div>',
            unsafe_allow_html=True)

generate_button = st.button("🚀 Generate, Visualize & Evaluate",
                            type="primary",
                            use_container_width=True)

if generate_button:
    if not os.path.exists("data/original.wav"):
        st.error("⚠️ No input audio found. Please upload or record audio first.")
    else:
        pert = None
        name = None

        attack_description = {
            "Neural Noise Generator": "AI-generated noise optimized to confuse ASR systems",
            "White Noise": "Simple Gaussian white noise",
            "FGSM": "Fast Gradient Sign Method adversarial attack"
        }

        st.markdown(
            f"**Selected Attack:** `{attack}` — {attack_description[attack]}"
        )

        # 2.1 Generate perturbed audio
        st.markdown("##### 🔄 Generating Perturbation")
        with st.spinner(f"Generating {attack} perturbation..."):
            try:
                if attack == "Neural Noise Generator":
                    params_used = generate_neural_noise(
                    "data/original.wav",
                    "data/nn_perturbed.wav",
                    privacy_level=privacy_level  # <-- use slider
                    )
                    pert = "data/nn_perturbed.wav"
                    name = "NNG"
                    st.info(
                    f"NNG Parameters →  ε = {params_used['epsilon']:.3f}, "
                    f"Gain = {params_used['gain']:.2f}, Temp = {params_used['temperature']:.2f}"        
                    )

                elif attack == "White Noise":
                    white_noise("data/original.wav", "data/white_noise.wav")
                    pert = "data/white_noise.wav"
                    name = "White Noise"
                else:  # FGSM
                    fgsm_attack("data/original.wav", "data/fgsm_attack.wav")
                    pert = "data/fgsm_attack.wav"
                    name = "FGSM"

                st.success(f"✅ {attack} perturbation generated successfully!")
            except Exception as e:
                st.error(f"❌ Attack generation failed: {e}")
                pert = None

        if pert and os.path.exists(pert):
            # 2.2 Audio comparison players
            st.markdown("##### 🎧 Audio Players")
            audio_col1, audio_col2 = st.columns(2)
            with audio_col1:
                st.markdown("**Original Audio**")
                st.audio("data/original.wav", format="audio/wav")
            with audio_col2:
                st.markdown(f"**Perturbed Audio ({attack})**")
                st.audio(pert, format="audio/wav")

            # Download button
            with open(pert, "rb") as f:
                st.download_button(
                    label="💾 Download Perturbed Audio",
                    data=f,
                    file_name=os.path.basename(pert),
                    mime="audio/wav",
                    use_container_width=True
                )

            st.markdown("---")

            # 2.3 Visual Comparison (Waveforms + Spectrogram + Diff)
            st.markdown("#### 👁️ Visual Analysis (Waveforms & Spectrograms)")
            with st.spinner("Rendering waveform, spectrogram and difference heatmap..."):
                compare_and_render(st, "data/original.wav", pert)

            st.markdown("---")

            # 2.4 Evaluation (ASR + Metrics)
            st.markdown("#### 📊 ASR Evaluation & Metrics")

            progress_bar = st.progress(0)
            status_text = st.empty()

            with st.spinner("Running Whisper ASR & computing metrics..."):
                try:
                    status_text.text("🔄 Transcribing original audio...")
                    progress_bar.progress(25)

                    status_text.text("🔄 Transcribing perturbed audio...")
                    progress_bar.progress(50)

                    status_text.text("🔄 Computing WER, PESQ, SNR...")
                    progress_bar.progress(75)

                    o_text, p_text, W, P, S, orig_lang, pert_lang = evaluate("data/original.wav", pert)

                    progress_bar.progress(100)
                    status_text.text("✅ Evaluation completed!")
                    time.sleep(0.5)
                    progress_bar.empty()
                    status_text.empty()

                    st.success("✅ Evaluation completed successfully!")
                except Exception as e:
                    progress_bar.empty()
                    status_text.empty()
                    st.error(f"❌ Evaluation failed: {e}")
                    import traceback
                    with st.expander("🔍 Error Details"):
                        st.code(traceback.format_exc())
                    o_text, p_text, W, P, S = "", "", -1.0, float("nan"), float("nan")
                    orig_lang, pert_lang = "unknown", "unknown"

            # Save metrics
            try:
                save_metrics(name, (o_text, p_text, W, P, S, orig_lang, pert_lang))
            except Exception as e:
                st.warning(f"⚠️ Could not save metrics: {e}")

            # 2.5 Show Transcriptions with detected languages
            st.markdown("#### 📝 Transcription Results")
            trans_col1, trans_col2 = st.columns(2)
            with trans_col1:
                st.markdown(f"**Original Transcription** (Detected: `{orig_lang}`)")
                if o_text:
                    st.markdown(f'<div class="success-box">{o_text}</div>',
                                unsafe_allow_html=True)
                else:
                    st.markdown('<div class="warning-box">_(empty transcription)_</div>',
                                unsafe_allow_html=True)

            with trans_col2:
                st.markdown(f"**Perturbed Transcription** ({attack}) (Detected: `{pert_lang}`)")
                if p_text:
                    st.markdown(f'<div class="info-box">{p_text}</div>',
                                unsafe_allow_html=True)
                else:
                    st.markdown('<div class="warning-box">_(empty transcription)_</div>',
                                unsafe_allow_html=True)
            
            # Show language mismatch as qualitative privacy signal
            if orig_lang != pert_lang and orig_lang != "unknown" and pert_lang != "unknown":
                st.markdown("""
                <div class="warning-box">
                    <strong>⚠️ Language Mismatch Detected!</strong><br>
                    The attack confused the ASR so much that it detected a different language.<br>
                    This is a strong qualitative signal of privacy protection!
                </div>
                """, unsafe_allow_html=True)

            st.markdown("---")

            # 2.6 Metrics Cards
            st.markdown("#### 📈 Privacy & Quality Metrics")
            metric_col1, metric_col2, metric_col3 = st.columns(3)

            wer_value = W if isinstance(W, (int, float)) and W >= 0 else None
            pesq_value = P if isinstance(P, (int, float)) and P > 0 else None
            snr_value = S if isinstance(S, (int, float)) and S == S else None

            with metric_col1:
                st.markdown("##### Word Error Rate (WER)")
                if wer_value is not None:
                    st.metric(
                        "WER",
                        f"{wer_value:.3f}",
                        help="Higher WER = better privacy (ASR makes more mistakes)."
                    )
                    if wer_value > 0.5:
                        st.success("✅ Excellent privacy protection!")
                    elif wer_value > 0.3:
                        st.info("ℹ️ Good privacy protection.")
                    else:
                        st.warning("⚠️ Low privacy protection.")
                else:
                    st.metric("WER", "N/A")

            with metric_col2:
                st.markdown("##### Perceptual Quality (PESQ)")
                if pesq_value is not None:
                    st.metric(
                        "PESQ",
                        f"{pesq_value:.3f}",
                        help="Higher PESQ = better audio quality (1–5 scale)."
                    )
                else:
                    st.metric("PESQ", "N/A")

            with metric_col3:
                st.markdown("##### Signal-to-Noise Ratio (SNR)")
                if snr_value is not None:
                    st.metric(
                        "SNR",
                        f"{snr_value:.2f} dB",
                        help="Higher SNR = better audio quality."
                    )
                else:
                    st.metric("SNR", "N/A")

            # Privacy score bar
            st.markdown("##### 🔐 Privacy Score (based on WER)")
            if wer_value is not None and wer_value >= 0:
                privacy_score = min(100, int(wer_value * 100))
                st.progress(privacy_score / 100)
                st.caption(
                    f"Estimated Privacy Protection Score: {privacy_score}% "
                    f"(WER = {wer_value:.3f})"
                )
            else:
                st.caption("Privacy score unavailable (WER missing).")

            st.markdown("---")

            # 2.7 Research Graphs
            if os.path.exists("results/metrics_report.json"):
                st.markdown("#### 📊 Research Visualizations (Across Attacks)")
                if st.button("📈 Generate Research Graphs", use_container_width=True):
                    try:
                        with st.spinner("Generating plots..."):
                            plot_metrics()
                        files = sorted(os.listdir("results"))
                        plot_files = [
                            f for f in files
                            if f.startswith("plot_") and
                               f.lower().endswith((".png", ".jpg", ".jpeg"))
                        ]
                        if not plot_files:
                            st.error(
                                "No plot_*.png files found in results/. "
                                "Ensure plot_metrics() saves images there."
                            )
                        else:
                            cols = st.columns(2)
                            for i, fname in enumerate(plot_files):
                                col = cols[i % 2]
                                with col:
                                    st.image(
                                        os.path.join("results", fname),
                                        caption=fname,
                                        use_container_width=True
                                    )
                    except Exception as e:
                        st.error(f"❌ Could not generate plots: {e}")
                        import traceback
                        with st.expander("🔍 Traceback"):
                            st.code(traceback.format_exc())
                        try:
                            st.write("results/ listing:", sorted(os.listdir("results")))
                        except Exception:
                            pass

            # 2.8 Per-Attack Comparison (NNG vs White Noise vs FGSM)
            st.markdown("#### 🔬 Per-Attack Comparison (NNG vs White Noise vs FGSM)")

            if st.button("📉 Compare All Attacks", use_container_width=True):
                try:
                    with st.spinner("Generating comparison table & graph..."):
                        result = research_plots.compare_attacks_table_and_graph()

                    if result is None:
                        st.warning("No metrics found. Run at least one attack first.")
                    else:
                        table_path, graph_path = result

                        st.success("Comparison generated successfully!")

            # Display table
                        with open(table_path, "r") as f:
                            st.code(f.read(), language="text")

            # Display graph
                        st.image(
                            graph_path,
                            caption="Attack Comparison: WER | PESQ | SNR",
                            use_container_width=True
            )

                except Exception as e:
                    st.error(f"❌ Comparison failed: {e}")
                    import traceback
                    with st.expander("🔍 Details"):
                        st.code(traceback.format_exc())


# -------------------------------------------------------------------
# Footer
# -------------------------------------------------------------------
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; padding: 1.5rem;">
    <p><strong>SoundCloak</strong> — Protecting Voice Privacy with Neural Noise</p>
    <p style="font-size: 0.9rem;">All files and results are saved in the project directory.</p>
</div>
""", unsafe_allow_html=True)
