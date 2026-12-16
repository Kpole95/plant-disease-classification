"""Batch inference with ONNX Runtime."""

import csv
import json
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import onnxruntime
import tritonclient.http as triton_http
from omegaconf import DictConfig
from PIL import Image

from plant_disease_classification.constants import (
    IMAGE_EXTENSIONS,
    ONNX_INPUT_NAME,
    ONNX_OUTPUT_NAME,
    TRITON_INPUT_DATATYPE,
)
from plant_disease_classification.datamodule import build_eval_transform

Predictor = Callable[[np.ndarray], np.ndarray]


def find_images(images_path: Path) -> list[Path]:
    """Return a single image or all images below a directory."""
    if images_path.is_file():
        return [images_path]
    return sorted(
        path
        for path in images_path.rglob("*")
        if path.suffix.lower() in IMAGE_EXTENSIONS
    )


def iterate_batches(
    image_paths: list[Path], image_size: int, batch_size: int
) -> Iterator[tuple[list[Path], np.ndarray]]:
    """Yield image paths with their preprocessed float32 NCHW batch."""
    transform = build_eval_transform(image_size)
    for start in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[start : start + batch_size]
        tensors = [
            transform(Image.open(path).convert("RGB")).numpy() for path in batch_paths
        ]
        yield batch_paths, np.stack(tensors).astype(np.float32)


def onnx_predictor(onnx_path: Path) -> Predictor:
    """Return a function that runs the exported model with ONNX Runtime."""
    session = onnxruntime.InferenceSession(str(onnx_path))

    def predict(batch: np.ndarray) -> np.ndarray:
        return session.run([ONNX_OUTPUT_NAME], {ONNX_INPUT_NAME: batch})[0]

    return predict


def triton_predictor(url: str, model_name: str) -> Predictor:
    """Return a function that sends batches to Triton over HTTP."""
    client = triton_http.InferenceServerClient(url=url)
    if not client.is_model_ready(model_name):
        raise ConnectionError(f"Triton model '{model_name}' is not ready at {url}")

    def predict(batch: np.ndarray) -> np.ndarray:
        model_input = triton_http.InferInput(
            ONNX_INPUT_NAME, list(batch.shape), TRITON_INPUT_DATATYPE
        )
        model_input.set_data_from_numpy(batch)
        response = client.infer(
            model_name,
            inputs=[model_input],
            outputs=[triton_http.InferRequestedOutput(ONNX_OUTPUT_NAME)],
        )
        return response.as_numpy(ONNX_OUTPUT_NAME)

    return predict


def run_inference(
    config: DictConfig, images_path: Path, predictor: Predictor
) -> list[dict[str, str | float]]:
    """Predict top-k classes for every image and write a CSV report."""
    inference_config = config.inference
    class_names = json.loads(
        Path(config.export.labels_path).read_text(encoding="utf-8")
    )
    image_paths = find_images(images_path)
    if not image_paths:
        raise FileNotFoundError(f"No images found in {images_path}")

    rows = []
    for batch_paths, batch in iterate_batches(
        image_paths, config.data.image_size, inference_config.batch_size
    ):
        probabilities = predictor(batch)
        top_indices = np.argsort(-probabilities, axis=1)[:, : inference_config.top_k]
        for path, sample_probabilities, indices in zip(
            batch_paths, probabilities, top_indices, strict=True
        ):
            rows.append(
                {
                    "image": str(path),
                    "true_folder": path.parent.name,
                    "predicted": class_names[indices[0]],
                    "confidence": round(float(sample_probabilities[indices[0]]), 4),
                    "top_k": "; ".join(
                        f"{class_names[index]}={sample_probabilities[index]:.3f}"
                        for index in indices
                    ),
                }
            )

    predictions_path = Path(inference_config.predictions_path)
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    with predictions_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    matches = sum(row["predicted"] == row["true_folder"] for row in rows)
    print(f"Saved {len(rows)} predictions to {predictions_path}.")
    print(f"Folder-label agreement: {matches}/{len(rows)}")
    return rows
