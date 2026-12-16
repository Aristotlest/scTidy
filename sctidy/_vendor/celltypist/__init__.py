"""Pinned CellTypist 1.7.1 training and prediction closure (see NOTICE and SOURCE_MANIFEST.json)."""
from . import classifier, models
from .annotate import annotate
from .classifier import AnnotationResult, Classifier
from .models import Model
from .train import train

__all__ = ["AnnotationResult", "Classifier", "Model", "annotate", "classifier", "models", "train"]
__version__ = "1.7.1"
