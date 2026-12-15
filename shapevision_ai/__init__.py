"""ShapeVision AI: offline inference for the ECCE4216 Case Study 6 object-localisation models.

Deployment runtime only (numpy, onnxruntime, pillow). The research code that trained the models is the
separate package `shapevision` (PyTorch); nothing here imports it.
"""
from .engine import (CLASSES, Engine, InputError, ModelError, Prediction, Registry, as_batch, clip_corners,  # noqa: F401
                     corners_px, iou, softmax)
from .synthetic import SceneControls, make_batch, make_scene, training_pool                               # noqa: F401

__version__ = '1.0.0'
