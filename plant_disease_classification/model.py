"""Lightning module wrapping a pretrained torchvision CNN."""

import lightning.pytorch as pl
import torch
from torch import nn
from torchmetrics import MetricCollection
from torchmetrics.classification import (
    MulticlassAccuracy,
    MulticlassConfusionMatrix,
    MulticlassF1Score,
)
from torchvision import models

from plant_disease_classification.constants import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    RGB_CHANNELS,
)


def build_backbone(
    architecture: str, num_classes: int, pretrained: bool, dropout: float
) -> nn.Module:
    """Load a torchvision model and replace its classification head."""
    backbone = models.get_model(architecture, weights="DEFAULT" if pretrained else None)

    if hasattr(backbone, "fc"):
        backbone.fc = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(backbone.fc.in_features, num_classes)
        )
        return backbone

    last_layer = backbone.classifier[-1]
    backbone.classifier[-1] = nn.Linear(last_layer.in_features, num_classes)
    for layer in backbone.classifier:
        if isinstance(layer, nn.Dropout):
            layer.p = dropout
    return backbone


class PlantDiseaseClassifier(pl.LightningModule):
    """Image classifier that takes [0, 1] RGB tensors and returns logits."""

    def __init__(
        self,
        num_classes: int,
        class_names: list[str],
        architecture: str,
        pretrained: bool,
        dropout: float,
        learning_rate: float,
        weight_decay: float,
        max_epochs: int,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.backbone = build_backbone(architecture, num_classes, pretrained, dropout)
        channel_shape = (1, RGB_CHANNELS, 1, 1)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(channel_shape))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(channel_shape))
        self.loss_function = nn.CrossEntropyLoss()

        metrics = MetricCollection(
            {
                "acc": MulticlassAccuracy(num_classes=num_classes),
                "f1": MulticlassF1Score(num_classes=num_classes, average="macro"),
            }
        )
        self.train_metrics = metrics.clone(prefix="train_")
        self.val_metrics = metrics.clone(prefix="val_")
        self.test_metrics = metrics.clone(prefix="test_")
        self.test_confusion = MulticlassConfusionMatrix(num_classes=num_classes)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.backbone((images - self.mean) / self.std)

    def _shared_step(
        self, batch: tuple[torch.Tensor, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        images, labels = batch
        logits = self(images)
        loss = self.loss_function(logits, labels)
        return loss, logits.argmax(dim=1), labels

    def training_step(self, batch, batch_idx):
        loss, predictions, labels = self._shared_step(batch)
        self.train_metrics.update(predictions, labels)
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log_dict(self.train_metrics, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        loss, predictions, labels = self._shared_step(batch)
        self.val_metrics.update(predictions, labels)
        self.log("val_loss", loss, on_epoch=True, prog_bar=True)
        self.log_dict(self.val_metrics, on_epoch=True, prog_bar=True)

    def test_step(self, batch, batch_idx):
        loss, predictions, labels = self._shared_step(batch)
        self.test_metrics.update(predictions, labels)
        self.test_confusion.update(predictions, labels)
        self.log("test_loss", loss, on_epoch=True)
        self.log_dict(self.test_metrics, on_epoch=True)

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.learning_rate,
            weight_decay=self.hparams.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.hparams.max_epochs
        )
        return {"optimizer": optimizer, "lr_scheduler": scheduler}


class InferenceWrapper(nn.Module):
    """Export-time wrapper that adds softmax post-processing to the classifier."""

    def __init__(self, classifier: PlantDiseaseClassifier):
        super().__init__()
        self.classifier = classifier

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.classifier(images), dim=1)
