"""Following more than one person: sparring (two fighters, Fighter A and Fighter B)."""

from .colour import colour_distance, torso_signature
from .sparring import FIGHTERS, SparringPipeline

__all__ = ["FIGHTERS", "SparringPipeline", "colour_distance", "torso_signature"]
