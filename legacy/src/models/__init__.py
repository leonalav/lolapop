"""Models package: Quantized linear layers, GLA attention, and Prelude–Core–Coda architecture."""

from .quantized_linear import AdaptiveIFLinear, create_if_linear_layer
from .gla_attention import KeyTiedGLA, create_gla_head
from .architecture import (
    RMSNorm,
    SwiGLUFFN,
    CoreBlock,
    PreludeBlock,
    CodaBlock,
    SpikingGLATransformer,
)

__all__ = [
    "AdaptiveIFLinear",
    "create_if_linear_layer",
    "KeyTiedGLA",
    "create_gla_head",
    "RMSNorm",
    "SwiGLUFFN",
    "CoreBlock",
    "PreludeBlock",
    "CodaBlock",
    "SpikingGLATransformer",
]
