"""One-off: make a text-only copy of google/gemma-3-4b-it (drop the vision tower and projector).

torch 2.5 cannot train the multimodal Gemma3 class (its mask code needs torch>=2.6), but the text-only
Gemma3Text classes work. The weights are unchanged, only renamed: language_model.model.* -> model.*.
Writes models/gemma-3-4b-it-text/ (config, tokenizer, safetensors).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT  # noqa: E402

import glob  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from safetensors import safe_open  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
from transformers import AutoConfig, AutoTokenizer  # noqa: E402

src = snapshot_download("google/gemma-3-4b-it", local_files_only=True)
out = os.path.join(ROOT, "models", "gemma-3-4b-it-text")
os.makedirs(out, exist_ok=True)
cfg = AutoConfig.from_pretrained(src).text_config
cfg.architectures = ["Gemma3ForCausalLM"]
cfg.save_pretrained(out)
AutoTokenizer.from_pretrained(src).save_pretrained(out)
tensors = {}
for f in sorted(glob.glob(os.path.join(src, "*.safetensors"))):
    with safe_open(f, "pt") as z:
        for k in z.keys():
            if k.startswith("language_model.model."):
                tensors["model." + k[len("language_model.model."):]] = z.get_tensor(k)
print(len(tensors), "tensors,", round(sum(t.numel() for t in tensors.values()) / 1e9, 2), "B params")
save_file(tensors, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
print("wrote", out)
