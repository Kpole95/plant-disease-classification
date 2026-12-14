"""Model training with PyTorch Lightning and MLflow tracking."""

import json
import subprocess
from pathlib import Path

import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import MLFlowLogger
from omegaconf import DictConfig, OmegaConf

from plant_disease_classification.datamodule import PlantDiseaseDataModule
from plant_disease_classification.model import PlantDiseaseClassifier
from plant_disease_classification.plotting import MetricHistory, save_training_plots


def get_git_commit() -> str:
    """Return the current Git commit hash, or 'unknown' outside a repository."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"
    return result.stdout.strip()


def build_logger(config: DictConfig) -> MLFlowLogger:
    """Create the MLflow logger and record hyperparameters and code version."""
    logger = MLFlowLogger(
        experiment_name=config.logging.experiment_name,
        run_name=config.logging.run_name,
        tracking_uri=config.logging.tracking_uri,
    )
    logger.log_hyperparams(OmegaConf.to_container(config, resolve=True))
    logger.experiment.set_tag(logger.run_id, "git_commit", get_git_commit())
    return logger


def build_model(config: DictConfig, class_names: list[str]) -> PlantDiseaseClassifier:
    """Instantiate the classifier from the model config."""
    return PlantDiseaseClassifier(
        num_classes=len(class_names),
        class_names=class_names,
        architecture=config.model.architecture,
        pretrained=config.model.pretrained,
        dropout=config.model.dropout,
        learning_rate=config.model.learning_rate,
        weight_decay=config.model.weight_decay,
        max_epochs=config.training.max_epochs,
    )


def save_labels(class_names: list[str], labels_path: Path) -> None:
    """Store the label-index to class-name mapping next to the model."""
    labels_path.parent.mkdir(parents=True, exist_ok=True)
    labels_path.write_text(json.dumps(class_names, indent=2), encoding="utf-8")


def train_model(config: DictConfig) -> dict[str, float | str]:
    """Fit the classifier, test the best checkpoint and save plots and labels."""
    pl.seed_everything(config.seed, workers=True)
    training_config = config.training

    datamodule = PlantDiseaseDataModule(config.data)
    datamodule.setup("fit")
    class_names = datamodule.class_names

    logger = build_logger(config)
    history = MetricHistory()
    checkpoint = ModelCheckpoint(
        dirpath=training_config.checkpoint_dir,
        filename=training_config.checkpoint_name,
        monitor=training_config.monitor,
        mode=training_config.monitor_mode,
        save_top_k=1,
        enable_version_counter=False,
    )
    early_stopping = EarlyStopping(
        monitor=training_config.monitor,
        mode=training_config.monitor_mode,
        patience=training_config.early_stopping_patience,
    )
    trainer = pl.Trainer(
        max_epochs=training_config.max_epochs,
        accelerator=training_config.accelerator,
        devices=training_config.devices,
        logger=logger,
        callbacks=[history, checkpoint, early_stopping],
        log_every_n_steps=training_config.log_every_n_steps,
    )

    trainer.fit(build_model(config, class_names), datamodule=datamodule)

    best_model = PlantDiseaseClassifier.load_from_checkpoint(checkpoint.best_model_path)
    test_results = trainer.test(best_model, datamodule=datamodule)[0]

    plot_paths = save_training_plots(
        history=history.history,
        confusion=best_model.test_confusion.compute().cpu().numpy(),
        class_names=class_names,
        plots_dir=Path(training_config.plots_dir),
        figsize=tuple(training_config.plot_figsize),
        confusion_figsize=tuple(training_config.confusion_figsize),
        dpi=training_config.plot_dpi,
    )
    for plot_path in plot_paths:
        logger.experiment.log_artifact(logger.run_id, str(plot_path), "plots")

    save_labels(class_names, Path(config.export.labels_path))

    return {
        "best_checkpoint": checkpoint.best_model_path,
        "mlflow_run_id": logger.run_id,
        **test_results,
    }
