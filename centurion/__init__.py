"""Centurion: an educational 100-layer MoE transformer you can look inside."""
from .config import CenturionConfig, centurion_100, centurion_x, tiny, get_config, PRESETS
from .model import CenturionModel, CenturionOutput
from .losses import centurion_loss
from .tokenizer import ByteTokenizer

__all__ = ["CenturionConfig", "centurion_100", "centurion_x", "tiny", "get_config", "PRESETS",
           "CenturionModel", "CenturionOutput", "centurion_loss", "ByteTokenizer"]
__version__ = "1.0.0"
