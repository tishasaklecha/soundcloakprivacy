import os
import tempfile
import numpy as np
import soundfile as sf

from lnng_inference import generate_neural_noise
from asr_and_metrics import evaluate


def generate_short_wav(path, sr=16000, dur=2.0):
    """Generate a simple sine tone for testing."""
    t = np.linspace(0, dur, int(sr * dur), endpoint=False)
    wav = 0.1 * np.sin(2 * np.pi * 220.0 * t).astype("float32")
    sf.write(path, wav, sr)


def main():
    """Smoke test: generate perturbed audio and evaluate metrics."""
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "src.wav")
        dst = os.path.join(td, "pert.wav")
        generate_short_wav(src)
        params = generate_neural_noise(src, dst, privacy_level=50)
        assert os.path.exists(dst), "Perturbed file not created"
        # smoke evaluate
        res = evaluate(src, dst)
        print("evaluate ->", res[:5])
        print("application_test: OK", params)


if __name__ == "__main__":
    main()



"""
print("APP LOADED")

# app.py
import streamlit as st
import os
from audio_attacks import white_noise, fgsm_attack
from lnng_inference import generate_neural_noise
#from utils import compute_snr
from asr_and_metrics import evaluate, save_metrics
import research_plots
import sounddevice as sd
import soundfile as sf
import time
st.write("App loaded successfully.")

st.set_page_config(page_title="SoundCloak — Neural Noise Privacy", layout="centered")

st.title("🔊 SoundCloak — Neural Noise Voice Privacy System")

os.makedirs("data", exist_ok=True)
os.makedirs("results", exist_ok=True)

col1, col2 = st.columns([3,1])

with col1:
    st.header("Input audio")
    uploaded = st.file_uploader("Upload a WAV file (or use microphone below)", type=["wav"])

    duration = st.number_input("Recording duration (seconds)", min_value=1, max_value=30, value=6, step=1)

    if st.button("🎤 Record from Microphone"):
        st.info("Recording... please speak clearly into your microphone.")
        fs = 16000
        try:
            recording = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype='float32')
            sd.wait()
            sf.write("data/original.wav", recording, fs)
            st.success("Recording saved to data/original.wav")
            # show audio player
            st.audio("data/original.wav")
        except Exception as e:
            st.error(f"Recording failed: {e}")

    if uploaded:
        # save uploaded file to data/original.wav
        with open("data/original.wav", "wb") as f:
            f.write(uploaded.getbuffer())
        st.success("Uploaded audio saved to data/original.wav")
        st.audio("data/original.wav")

with col2:
    st.header("Options")
    attack = st.radio("Select Attack", ["Neural Noise Generator", "White Noise", "FGSM"])
    st.write("Model & files:")
    st.write("- Wave-U-Net checkpoint: models/waveunet_pretrained.pth")
    st.write("- Whisper model will be loaded (base) for ASR")

if st.button("Generate & Evaluate"):
    # ensure original exists
    if not os.path.exists("data/original.wav"):
        st.error("No input audio found. Upload or record first.")
    else:
        if attack == "Neural Noise Generator":
            try:
                generate_neural_noise("data/original.wav", "data/nn_perturbed.wav")
                pert = "data/nn_perturbed.wav"
                name = "NNG"
            except Exception as e:
                st.error(f"NNG failed: {e}")
                pert = None
        elif attack == "White Noise":
            white_noise("data/original.wav", "data/white_noise.wav")
            pert = "data/white_noise.wav"
            name = "White Noise"
        else:
            fgsm_attack("data/original.wav", "data/fgsm_attack.wav")
            pert = "data/fgsm_attack.wav"
            name = "FGSM"

        if pert and os.path.exists(pert):
            st.audio(pert)
            with st.spinner("Running ASR and metrics (Whisper may download the model on first run)..."):
                try:
                    o_text, p_text, W, P, S = evaluate("data/original.wav", pert)
                except Exception as e:
                    st.error(f"Evaluation failed: {e}")
                    o_text, p_text, W, P, S = "", "", -1, -1, -999

            save_metrics(name, (o_text, p_text, W, P, S))
            st.subheader("Results")
            st.write("**Transcription (perturbed):**")
            st.write(p_text)
            st.write("")
            st.write(f"**WER:** {W:.3f}  |  **PESQ:** {P:.3f}  |  **SNR:** {S:.3f}")

            # Download button for perturbed audio
            with open(pert, "rb") as f:
                st.download_button(label="Download perturbed audio", data=f, file_name=os.path.basename(pert), mime="audio/wav")

            # show research plots if available
            if os.path.exists("results/metrics_report.json"):
                if st.button("Show Research Graphs (from results)"):
                    try:
                        research_plots.plot_metrics()
                        st.image("results/plot_wer.png", caption="WER")
                        st.image("results/plot_pesq.png", caption="PESQ")
                        st.image("results/plot_tradeoff.png", caption="SNR vs WER")
                    except Exception as e:
                        st.error(f"Could not generate plots: {e}")
        else:
            st.error("Perturbed audio was not generated due to an earlier error.")

st.markdown("---")
st.write("Project files and logs are saved under the project folder.")
"""