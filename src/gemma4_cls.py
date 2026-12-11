"""Sequence classification for the text-only Gemma 4 model (transformers 5.5.1 ships Gemma4TextModel but no
classification class for it). Same design as the library's Gemma3TextForSequenceClassification: the generic
last-non-pad-token head on top of the text model. Importing this module registers it, so
AutoModelForSequenceClassification.from_pretrained works on a gemma4_text checkpoint (see extract_gemma4_text.py).
"""
from transformers import AutoModelForSequenceClassification
from transformers.modeling_layers import GenericForSequenceClassification
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4PreTrainedModel


class Gemma4TextForSequenceClassification(GenericForSequenceClassification, Gemma4PreTrainedModel):
    config: Gemma4TextConfig
    config_class = Gemma4TextConfig
    input_modalities = ("text",)


try:
    AutoModelForSequenceClassification.register(Gemma4TextConfig, Gemma4TextForSequenceClassification)
except ValueError:   # already registered (module imported twice)
    pass


# ---- loading helpers (used by train_llm / window_predict / score_decoded for every model) ----
import json  # noqa: E402
import os  # noqa: E402


def is_gemma4(model_path):
    cfg = os.path.join(model_path, "config.json")
    return os.path.isfile(cfg) and json.load(open(cfg)).get("model_type") == "gemma4_text"


def device_map(model_path):
    """Gemma 4's per-layer embedding table (2.8B params, ~5.6 GB in bf16, not quantized by bitsandbytes) stays in
    CPU RAM: it is only a lookup, so this costs little time and lets the model fit an 8 GB GPU."""
    if not is_gemma4(model_path):
        return {"": 0}
    return {"model.embed_tokens_per_layer": "cpu", "model.embed_tokens": 0, "model.per_layer_model_projection": 0,
            "model.per_layer_projection_norm": 0, "model.layers": 0, "model.norm": 0, "model.rotary_emb": 0,
            "score": 0}


def prepare(model, model_path):
    """peft's prepare_model_for_kbit_training, except for Gemma 4: there it would upcast the CPU embedding table to
    fp32 (~11 GB of RAM). Freezing + gradient checkpointing is all LoRA needs."""
    if not is_gemma4(model_path):
        from peft import prepare_model_for_kbit_training
        return prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    for p in model.parameters():
        p.requires_grad = False
    # accelerate's "cpu" offload would copy the 5.6 GB table to the GPU on every forward. Instead keep the real
    # weight in CPU RAM and do the lookup there; only the looked-up rows (batch x tokens x 42*256) go to the GPU.
    import torch
    from accelerate.hooks import remove_hook_from_module
    from safetensors import safe_open
    emb = model.model.embed_tokens_per_layer
    hook = getattr(emb, "_hf_hook", None)
    w = None
    if hook is not None and getattr(hook, "weights_map", None) is not None:
        w = hook.weights_map["weight"]   # the offload already holds the table in CPU RAM: reuse it, no second copy
    remove_hook_from_module(emb)
    if w is None or w.device.type == "meta":
        with safe_open(os.path.join(model_path, "model.safetensors"), "pt") as z:
            w = z.get_tensor("model.embed_tokens_per_layer.weight")
    print(f"Gemma 4 per-layer embedding table on CPU: {tuple(w.shape)} {w.dtype}", flush=True)
    emb.weight = torch.nn.Parameter(w.to(torch.bfloat16 if model.dtype == torch.float32 else model.dtype),
                                    requires_grad=False)
    emb.embed_scale = torch.tensor(emb.scalar_embed_scale)
    lookup, gpu = emb.forward, model.model.embed_tokens.weight.device
    emb.forward = lambda input_ids: lookup(input_ids.to("cpu")).to(gpu)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    return model
