"""East Frisian OmniVoice demo and preset-voice API."""

# ZeroGPU must initialize before Torch.
import spaces

import logging
import os
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import gradio as gr
import soundfile as sf
import torch
from gradio.processing_utils import save_bytes_to_cache
from huggingface_hub import hf_hub_download, snapshot_download
from omnivoice.models.omnivoice import VoiceClonePrompt

from audio_provenance import append_wav_provenance, apply_audioseal_watermark
from model import BEST_GEN, LANGUAGE_ID, load_model
from spoken_text import normalize_for_speech

ROOT = Path(__file__).resolve().parent
SPACE_ID = "VanModers114/East-Frisian-TTS-Test"
ADAPTER_ID = os.getenv("ADAPTER_REPO_ID", "VanModers114/East_Frisian_OmniVoice")
ADAPTER_REVISION = os.getenv("ADAPTER_REVISION", "1bf4f5d36afa3968704b66c4f936c7c045aefb27")
MAX_TEXT_CHARS = 2_000
MAX_REFERENCE_SECONDS = 20
VOICES = [("Synthetic female", "female"), ("Synthetic male", "male")]
STEPS = {"standard": 32, "fast": 16, "high": BEST_GEN["num_step"]}
EXAMPLE_TEXT = "Moin, woo gaajt 't dii?"
LOGGER = logging.getLogger(__name__)


def space_asset(name, magic, revision=None):
    path = ROOT / name
    if path.is_file():
        with path.open("rb") as file:
            if file.read(len(magic)) == magic:
                return str(path)
    return hf_hub_download(os.getenv("SPACE_ID", SPACE_ID), name, repo_type="space", revision=revision)


NATIVE_AUDIO = space_asset("reference.wav", b"RIFF", "9ddfe08aca0c0f88ec3409853cc1f33ce066131f")
NATIVE_TEXT = (ROOT / "reference.txt").read_text(encoding="utf-8").strip()
PRESETS = {voice: VoiceClonePrompt.load(space_asset(f"voices/{voice}.pt", b"PK")) for _, voice in VOICES}
adapter_path = os.getenv("OMNIVOICE_ADAPTER_PATH") or snapshot_download(
    ADAPTER_ID, revision=ADAPTER_REVISION,
    allow_patterns=["adapter_config.json", "adapter_model.safetensors"],
)
model = load_model(
    adapter_path, os.getenv("OMNIVOICE_DEVICE", "cuda:0"),
    checkpoint=os.getenv("OMNIVOICE_BASE_PATH"),
)


def gpu_duration(text, steps, voice=None, reference=None, ref_text=None):
    # Budget long requests by both text length and diffusion steps. Custom
    # prompts need extra time to run the reference codec encoder.
    base_seconds = 20 if reference is not None else 10
    return base_seconds + (len(text) * steps + 1599) // 1600


@spaces.GPU(duration=gpu_duration)
@torch.inference_mode()
def generate_audio(text, steps, voice=None, reference=None, ref_text=None):
    started = perf_counter()
    if voice is not None:
        prompt = PRESETS[voice]
    else:
        samples, sample_rate = reference
        prompt = model.create_voice_clone_prompt((samples, sample_rate), ref_text=ref_text)
    torch.manual_seed(0)
    audio = model.generate(
        text=text, language=LANGUAGE_ID, voice_clone_prompt=prompt,
        num_step=steps, guidance_scale=BEST_GEN["guidance_scale"],
    )[0]
    LOGGER.info("OmniVoice ran %d steps for %d chars in %.2fs with %.2fs output",
                steps, len(text), perf_counter() - started, len(audio) / model.sampling_rate)
    return audio


def validated_text(text):
    text = normalize_for_speech(text or "")
    if not text:
        raise gr.Error("Enter Oostfräisk text to synthesize.")
    if len(text) > MAX_TEXT_CHARS:
        raise gr.Error(f"Use at most {MAX_TEXT_CHARS} characters after expanding numbers and abbreviations.")
    return text


def watermarked_wav(audio):
    with TemporaryDirectory() as directory:
        wav = Path(directory) / "east-frisian.wav"
        sf.write(wav, audio, model.sampling_rate, subtype="PCM_16")
        apply_audioseal_watermark(wav)
        append_wav_provenance(wav, watermark_applied=True, generator="OmniVoice", model_repo_id=ADAPTER_ID)
        return wav.read_bytes()


def preset_wav(text, voice, steps):
    return watermarked_wav(generate_audio(text, steps, voice=voice))


# Short lookups are frequently repeated. Bound the cache and keep uploads out of it.
cached_preset_wav = lru_cache(maxsize=32)(preset_wav)


def speak(text, voice="female", quality="standard"):
    text = validated_text(text)
    if voice not in PRESETS or quality not in STEPS:
        raise gr.Error("Choose a supported synthetic voice and quality setting.")
    render = cached_preset_wav if len(text) <= 240 else preset_wav
    audio = render(text, voice, STEPS[quality])
    return save_bytes_to_cache(audio, "east-frisian.wav", preset_audio.GRADIO_CACHE)


def synthesize(text, ref_audio=None, ref_text=None):
    """Preserve the existing native-reference and upload API."""
    text = validated_text(text)
    if ref_audio:
        ref_text = (ref_text or "").strip()
        if not ref_text or len(ref_text) > MAX_TEXT_CHARS:
            raise gr.Error("Enter the exact reference transcript, up to 2,000 characters.")
    else:
        ref_audio, ref_text = NATIVE_AUDIO, NATIVE_TEXT

    try:
        with sf.SoundFile(ref_audio) as recording:
            sample_rate = recording.samplerate
            if not 1 <= recording.frames / sample_rate <= MAX_REFERENCE_SECONDS:
                raise gr.Error(f"Use a reference between 1 and {MAX_REFERENCE_SECONDS} seconds.")
            samples = recording.read(dtype="float32", always_2d=True).T.copy()
    except (OSError, RuntimeError) as exc:
        raise gr.Error("Could not read the reference recording. Try a WAV file.") from exc

    audio = generate_audio(text, STEPS["high"], reference=(samples, sample_rate), ref_text=ref_text)
    return save_bytes_to_cache(watermarked_wav(audio), "east-frisian.wav", reference_audio.GRADIO_CACHE)


with gr.Blocks(title="East Frisian TTS", delete_cache=(3600, 3600)) as demo:
    gr.Markdown("# East Frisian TTS\nNoncommercial Oostfräisk demo. Downloads contain AI-generated speech and an AudioSeal watermark.")
    with gr.Tab("Synthetic voices"):
        preset_text = gr.Textbox(label="Oostfräisk text", value=EXAMPLE_TEXT, lines=5, max_length=MAX_TEXT_CHARS)
        voice = gr.Dropdown(VOICES, value="female", label="Voice")
        quality = gr.Dropdown(
            [("Standard · 32 steps", "standard"), ("Fast · 16 steps", "fast"), ("High · 64 steps", "high")],
            value="standard", label="Quality",
        )
        speak_button = gr.Button("Generate speech", variant="primary")
        preset_audio = gr.Audio(label="Generated speech", format="wav")
        speak_button.click(speak, [preset_text, voice, quality], preset_audio, api_name="speak", concurrency_id="tts")
    with gr.Tab("Reference recording"):
        custom_text = gr.Textbox(label="Oostfräisk text", value=EXAMPLE_TEXT, lines=5, max_length=MAX_TEXT_CHARS)
        reference = gr.Audio(
            label="Reference recording", value=NATIVE_AUDIO, sources=["upload", "microphone"], type="filepath",
        )
        transcript = gr.Textbox(
            label="Reference transcript", value=NATIVE_TEXT, lines=2, max_length=MAX_TEXT_CHARS,
            info="If you replace the recording, use a clip you have permission to use and enter its exact transcript.",
        )
        reference_button = gr.Button("Generate speech", variant="primary")
        reference_audio = gr.Audio(label="Generated speech", format="wav")
        reference_button.click(
            synthesize, [custom_text, reference, transcript], reference_audio,
            api_name="synthesize", concurrency_id="tts",
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    demo.queue(default_concurrency_limit=1, max_size=10).launch(
        server_name="0.0.0.0", server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
    )
