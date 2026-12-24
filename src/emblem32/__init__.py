"""Rebuild an image as a stack of at most 32 editor shapes."""

from .layers import MAX_LAYERS, Layer, SearchConfig, render_layers
from .pipeline import Options, Result, build

__all__ = [
    "MAX_LAYERS",
    "Layer",
    "Options",
    "Result",
    "SearchConfig",
    "build",
    "render_layers",
]
__version__ = "0.4.1"
