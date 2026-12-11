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
