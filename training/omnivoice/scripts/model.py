"""Load OmniVoice with an optional East Frisian LoRA adapter."""

import torch
from omnivoice.models.omnivoice import OmniVoice
from omnivoice.utils import lang_map

from model_spec import LANGUAGE_ID, base_model_path

# Use the Gronings decoding settings for both systems in the first comparison.
BEST_GEN = {"num_step": 64, "guidance_scale": 1.5}

# East Frisian is not in OmniVoice's language list, and unknown IDs are silently
# mapped to None at inference, so register it.
lang_map.LANG_IDS.add(LANGUAGE_ID)
lang_map.LANG_NAME_TO_ID["east frisian low saxon"] = LANGUAGE_ID


def load_model(adapter=None, device="cuda:0", *, checkpoint=None) -> OmniVoice:
    """Base model if adapter is None, else merge LoRA on CPU before placement."""
    checkpoint = str(checkpoint or base_model_path())
    device = torch.device(device)
    dtype = torch.float32 if device.type == "cpu" else torch.bfloat16
    if adapter is None:
        return OmniVoice.from_pretrained(checkpoint, device_map=device, dtype=dtype).eval()
    from peft import PeftModel

    model = OmniVoice.from_pretrained(checkpoint, device_map=None, dtype=torch.float32)
    # Training does not attach the codec. Keep its matching projection names out of PEFT.
    codec, model.audio_tokenizer = model.audio_tokenizer, None
    model = PeftModel.from_pretrained(model, str(adapter), torch_device="cpu").merge_and_unload()
    # Merge in fp32 and keep the codec in fp32 for waveform encoding.
    model = model.to(dtype)
    model.audio_tokenizer = codec.float()
    return model.to(device).eval()
