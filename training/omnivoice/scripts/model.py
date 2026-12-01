"""Load OmniVoice with an optional East Frisian LoRA adapter."""

import torch
from omnivoice.models.omnivoice import OmniVoice
from omnivoice.utils import lang_map

from paths import LANGUAGE_ID, base_model_path

# Use the Gronings decoding settings for both systems in the first comparison.
BEST_GEN = {"num_step": 64, "guidance_scale": 1.5}

# East Frisian is not in OmniVoice's language list, and unknown IDs are silently
# mapped to None at inference, so register it.
lang_map.LANG_IDS.add(LANGUAGE_ID)
lang_map.LANG_NAME_TO_ID["east frisian low saxon"] = LANGUAGE_ID


def load_model(adapter=None, device="cuda:0") -> OmniVoice:
    """Base model if adapter is None, else merge LoRA on CPU before placement."""
    checkpoint = str(base_model_path())
    if adapter is None:
        return OmniVoice.from_pretrained(checkpoint, device_map=device, dtype=torch.bfloat16).eval()
    from peft import PeftModel

    model = OmniVoice.from_pretrained(checkpoint, device_map=None, dtype=torch.float32)
    model = PeftModel.from_pretrained(model, str(adapter), torch_device="cpu").merge_and_unload()
    # Merge in fp32, then cast, to avoid rounding the LoRA deltas into bf16 weights.
    model = model.to(torch.bfloat16)
    model.audio_tokenizer.float()  # .to() also cast the attached codec; it expects fp32 waveforms
    return model.to(device).eval()
