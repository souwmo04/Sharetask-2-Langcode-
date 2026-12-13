"""Make a text-only copy of a multimodal Gemma-3 checkpoint (drop the vision tower and projector).

torch 2.5 cannot train the multimodal Gemma3 class (its mask code needs torch>=2.6), but the text-only
Gemma3Text classes work, and they are what our Gemma members use. The weights are unchanged, only renamed:
language_model.model.* -> model.*. Converted shard by shard (a 12B model does not fit in RAM at once).

  python src/extract_gemma3_text.py                                  # google/gemma-3-4b-it -> models/gemma-3-4b-it-text
  python src/extract_gemma3_text.py --repo google/gemma-3-12b-it --out /tmp/gemma-3-12b-it-text --download --delete_src
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT  # noqa: E402

from huggingface_hub import snapshot_download  # noqa: E402
from safetensors import safe_open  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
from transformers import AutoConfig, AutoTokenizer  # noqa: E402

PREFIX = "language_model.model."


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--repo", default="google/gemma-3-4b-it")
    a.add_argument("--src", default=None, help="local checkpoint folder (e.g. a Kaggle Models input) instead of the hub")
    a.add_argument("--out", default=os.path.join(ROOT, "models", "gemma-3-4b-it-text"))
    a.add_argument("--download", action="store_true", help="allow downloading from the hub (default: local cache only)")
    a.add_argument("--delete_src", action="store_true", help="delete each source shard after converting it (saves disk)")
    args = a.parse_args()

    src = args.src or snapshot_download(args.repo, local_files_only=not args.download,
                                        allow_patterns=["*.json", "*.safetensors", "tokenizer*", "*.model"])
    os.makedirs(args.out, exist_ok=True)
    cfg = AutoConfig.from_pretrained(src).text_config
    cfg.architectures = ["Gemma3ForCausalLM"]
    cfg.save_pretrained(args.out)
    AutoTokenizer.from_pretrained(src).save_pretrained(args.out)

    shards = sorted(glob.glob(os.path.join(src, "*.safetensors")))
    weight_map, n_params = {}, 0
    for i, f in enumerate(shards, 1):
        name = f"model-{i:05d}-of-{len(shards):05d}.safetensors"
        tensors = {}
        with safe_open(f, "pt") as z:
            for k in z.keys():
                if k.startswith(PREFIX):
                    tensors["model." + k[len(PREFIX):]] = z.get_tensor(k)
        if tensors:
            save_file(tensors, os.path.join(args.out, name), metadata={"format": "pt"})
            weight_map.update({k: name for k in tensors})
            n_params += sum(t.numel() for t in tensors.values())
        print(f"shard {i}/{len(shards)}: {len(tensors)} text tensors", flush=True)
        del tensors
        if args.delete_src:
            os.remove(os.path.realpath(f))
    if not weight_map:
        sys.exit(f"no '{PREFIX}*' tensors found in {src}")
    json.dump({"metadata": {"total_size": n_params * 2}, "weight_map": weight_map},
              open(os.path.join(args.out, "model.safetensors.index.json"), "w"), indent=1)
    print(len(weight_map), "tensors,", round(n_params / 1e9, 2), "B params; wrote", args.out)


if __name__ == "__main__":
    main()
