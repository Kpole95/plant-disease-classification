"""ONNX export of the trained model."""

from pathlib import Path

import numpy as np
import onnxruntime
import torch
from omegaconf import DictConfig

from plant_disease_classification.constants import (
    ONNX_INPUT_NAME,
    ONNX_OUTPUT_NAME,
    RGB_CHANNELS,
)
from plant_disease_classification.model import InferenceWrapper, PlantDiseaseClassifier


def load_classifier(checkpoint_path: Path) -> PlantDiseaseClassifier:
    """Load the best checkpoint on CPU in evaluation mode."""
    return PlantDiseaseClassifier.load_from_checkpoint(
        checkpoint_path, map_location="cpu"
    ).eval()


def validate_onnx(
    onnx_path: Path, wrapper: InferenceWrapper, sample: torch.Tensor, tolerance: float
) -> float:
    """Compare ONNX Runtime output with PyTorch output on the same input."""
    session = onnxruntime.InferenceSession(str(onnx_path))
    onnx_output = session.run(None, {ONNX_INPUT_NAME: sample.numpy()})[0]
    with torch.no_grad():
        torch_output = wrapper(sample).numpy()
    max_difference = float(np.abs(onnx_output - torch_output).max())
    if max_difference > tolerance:
        raise ValueError(f"ONNX output differs from PyTorch by {max_difference}")
    return max_difference


def export_onnx(config: DictConfig) -> Path:
    """Export the classifier with softmax post-processing to ONNX."""
    export_config = config.export
    onnx_path = Path(export_config.onnx_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    wrapper = InferenceWrapper(load_classifier(Path(export_config.checkpoint_path)))
    wrapper.eval()
    image_size = config.data.image_size
    sample = torch.rand(2, RGB_CHANNELS, image_size, image_size)

    torch.onnx.export(
        wrapper,
        (sample,),
        str(onnx_path),
        input_names=[ONNX_INPUT_NAME],
        output_names=[ONNX_OUTPUT_NAME],
        dynamic_axes={ONNX_INPUT_NAME: {0: "batch"}, ONNX_OUTPUT_NAME: {0: "batch"}},
        opset_version=export_config.opset_version,
        dynamo=False,
    )
    difference = validate_onnx(
        onnx_path, wrapper, sample, export_config.validation_tolerance
    )
    print(f"Exported {onnx_path} (max difference vs PyTorch: {difference:.2e}).")
    return onnx_path
