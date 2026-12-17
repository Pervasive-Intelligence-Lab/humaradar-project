"""HumaRadar: a learned mmWave radar simulator for human motion. Inference only: a body mesh per frame goes in, the
radar's per-element responses and its image come out."""
from . import motion, viewer
from .model import Material, Result, Simulator, part_labels
from .radar import Radar

__all__ = ["Simulator", "Material", "Radar", "Result", "motion", "viewer", "part_labels"]
__version__ = "0.1.0"
