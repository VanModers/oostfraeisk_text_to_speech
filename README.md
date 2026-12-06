# East Frisian text-to-speech

Speech synthesis for East Frisian Low Saxon (Oostfräisk).

- [Piper ONNX voice](https://huggingface.co/VanModers114/East_Frisian_TTS) for local CPU inference.
- [OmniVoice LoRA adapter](https://huggingface.co/VanModers114/East_Frisian_OmniVoice) for the [Ooversetter](https://oostfraeisk.org/translator).

## Training

- [Piper training scripts](training/piper/) reproduce the existing ONNX voice.
- [OmniVoice training scripts](training/omnivoice/) fine-tunes a LoRA and renders a listening comparison.

### Piper

Use Linux/WSL with a CUDA GPU and a Python environment with
[Piper's training dependencies and compiled alignment extension](https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/TRAINING.md)
installed. This project was trained with Piper 1.4.2. Install `huggingface_hub`
in the same environment.

The dataset in `data/oostfraeisk/` contains 1,756 recordings, mono
22,050 Hz WAVs, and paired transcripts. `metadata_multispeaker.csv` uses
`utterance_id|speaker_label|text`, with labels `speaker_1` and `speaker_2`.
Some transcripts come from [Tatoeba](https://tatoeba.org/) under
[CC BY 2.0 France](https://creativecommons.org/licenses/by/2.0/fr/).

From the repository root:

```bash
python training/piper/train_piper.py --mode multi --max-epochs 3000
```

Training uses character input and a German Thorsten acoustic warm start.
The script downloads the pretrained checkpoint, trains both speakers, and
exports the final checkpoint with averaged embeddings to
`model_piper_multi/oostfraeisk.onnx` and its `.onnx.json` configuration.
It also generates listening samples. Use `--skip-checkpoint-samples` to skip
extra per-checkpoint exports, or `--checkpoint-selection best` to export
the lowest-validation-loss checkpoint. Run `--help` for all options.
Use `python training/piper/inspect_piper_logs.py --help` for log exports.

## Use Piper locally

Install Piper and the Hugging Face client:

```bash
pip install piper-tts huggingface_hub
```

Download the model from Hugging Face and generate speech locally:

```python
import wave

from huggingface_hub import hf_hub_download
from piper import PiperVoice

repo_id = "VanModers114/East_Frisian_TTS"
model_path = hf_hub_download(repo_id, "oostfraeisk.onnx")
config_path = hf_hub_download(repo_id, "oostfraeisk.onnx.json")
voice = PiperVoice.load(model_path, config_path=config_path)

with wave.open("oostfraeisk.wav", "wb") as wav_file:
    voice.synthesize_wav("Moin, woo gaajt 't dii?", wav_file)
```

## OmniVoice

The rank-32 LoRA uses the same corpus with extra weight on pronunciation examples.

[OmniVoice code](https://github.com/k2-fsa/OmniVoice/blob/08be0b4ccbac3e13e374e86fbfead4b4cac343e2/LICENSE)
is Apache-2.0. The [pretrained weights](https://huggingface.co/k2-fsa/OmniVoice/blob/c5fdb5ccb189668d56333f77ba2629f4cd7535f4/README.md#license)
are CC BY-NC. The bundled audio tokenizer has separate
[Boson Higgs Audio 2 and Meta Llama 3 terms](https://huggingface.co/k2-fsa/OmniVoice/blob/c5fdb5ccb189668d56333f77ba2629f4cd7535f4/audio_tokenizer/LICENSE).
