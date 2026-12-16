"""ONNX export of the trained model and Triton model-repository layout."""

import json
import shutil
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

TRITON_CONFIG_TEMPLATE = """name: "{model_name}"
backend: "onnxruntime"
max_batch_size: {max_batch_size}
input [
  {{
    name: "{input_name}"
    data_type: TYPE_FP32
    dims: [ {channels}, {image_size}, {image_size} ]
  }}
]
output [
  {{
    name: "{output_name}"
    data_type: TYPE_FP32
    dims: [ {num_classes} ]
  }}
]
dynamic_batching {{ }}
instance_group [
  {{
    count: {instance_count}
    kind: KIND_CPU
  }}
]
"""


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


def build_triton_repository(config: DictConfig) -> Path:
    """Copy the ONNX model into a Triton repository and write its config.pbtxt."""
    export_config = config.export
    triton_config = export_config.triton
    model_dir = Path(triton_config.model_repository) / triton_config.model_name
    version_dir = model_dir / str(triton_config.model_version)
    version_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(export_config.onnx_path, version_dir / "model.onnx")
    class_names = json.loads(
        Path(export_config.labels_path).read_text(encoding="utf-8")
    )
    (model_dir / "config.pbtxt").write_text(
        TRITON_CONFIG_TEMPLATE.format(
            model_name=triton_config.model_name,
            max_batch_size=triton_config.max_batch_size,
            input_name=ONNX_INPUT_NAME,
            output_name=ONNX_OUTPUT_NAME,
            channels=RGB_CHANNELS,
            image_size=config.data.image_size,
            num_classes=len(class_names),
            instance_count=triton_config.instance_count,
        ),
        encoding="utf-8",
    )
    print(f"Triton model repository ready at {model_dir.parent}.")
    return model_dir
