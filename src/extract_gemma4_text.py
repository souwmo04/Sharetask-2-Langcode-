"""One-off: make a text-only copy of google/gemma-4-E4B-it (drop the vision and audio towers).

transformers 5.5.1 has no classification class for the multimodal Gemma4 checkpoint, but the text model
(Gemma4TextModel) loads from a gemma4_text config; gemma4_cls.py adds the classification head. The weights are
unchanged, only renamed: <prefix>language_model.* -> model.*. Writes models/gemma-4-e4b-it-text/.
The download is ~16 GB, so it is cached in the project folder (hf_cache/, gitignored) rather than on D.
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

REPO_ID = "google/gemma-4-E4B-it"
src = snapshot_download(REPO_ID, local_files_only=True, cache_dir=os.path.join(ROOT, "hf_cache", "hub"))
out = os.path.join(ROOT, "models", "gemma-4-e4b-it-text")
os.makedirs(out, exist_ok=True)
cfg = AutoConfig.from_pretrained(src).text_config
cfg.architectures = ["Gemma4ForCausalLM"]
cfg.save_pretrained(out)
AutoTokenizer.from_pretrained(src).save_pretrained(out)
tensors, skipped = {}, {}
for f in sorted(glob.glob(os.path.join(src, "*.safetensors"))):
    with safe_open(f, "pt") as z:
        for k in z.keys():
            i = k.find("language_model.")
            if i >= 0:
                rest = k[i + len("language_model."):]
                rest = rest[len("model."):] if rest.startswith("model.") else rest
                tensors["model." + rest] = z.get_tensor(k)
            else:
                top = k.split(".")[1] if k.startswith("model.") else k.split(".")[0]
                skipped[top] = skipped.get(top, 0) + 1
print(len(tensors), "tensors,", round(sum(t.numel() for t in tensors.values()) / 1e9, 2), "B params; skipped:", skipped)
save_file(tensors, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
print("wrote", out)
