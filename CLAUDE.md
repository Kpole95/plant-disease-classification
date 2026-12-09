# Project: plant-disease-classification (MLOps course, Project 2)

Tomato leaf disease classification (10 PlantVillage tomato classes) with a CNN in
PyTorch Lightning. I am learning: explain what you change and why, keep changes
small, and let me run the commands myself.

## Environment

- Windows, Git Bash in VS Code, Docker installed, uv for dependencies.
- GPU: GeForce MX330 (Pascal, 2 GB) — too old for current PyTorch CUDA builds and
  TensorRT. Train on CPU (`accelerator: auto`); build TensorRT on Colab/Kaggle T4.

## Grading rules (a violation costs points; starred sections are mandatory)

- Package folder: `plant_disease_classification/` (snake_case). No code in repo root.
- uv + pyproject.toml + uv.lock. No unused dependencies.
- pre-commit: pre-commit-hooks, ruff (lint + format), prettier. No hardcoded args in
  hook invocations; tool settings go in pyproject.toml. `pre-commit run -a` must pass.
- PyTorch Lightning with built-in features (LightningModule, LightningDataModule,
  Trainer, ModelCheckpoint, EarlyStopping, MLFlowLogger). Training file must not hold
  data loading/preprocessing logic.
- DVC: `.dvc/config` with two remotes (data_storage, model_storage). `train` and
  `infer` pull via the DVC Python API. `download_data()` fetches from the public source
  (sparse git clone of github.com/spMohanty/PlantVillage-Dataset, raw/color/Tomato___*).
- Hydra: configs in `configs/` at repo root, groups per stage, single `config.yaml`
  with defaults, loaded via Compose API. No magic constants in code: config, or a
  `constants.py` for fixed globals (including plot sizes, DPI, thresholds).
- Logging: MLflow at `http://127.0.0.1:8080` (in config), log hyperparameters and git
  commit ID, at least 3 plots saved to `plots/` (exactly this folder).
- ONNX export, TensorRT conversion script, Triton Inference Server (README Infer section).
- CLI: one `commands.py` using Fire + Hydra Compose API. No argparse.
- `if __name__ == "__main__": main()` — exactly one call. No executable code or
  non-constant variables at module level (no `matplotlib.use()`; use
  `matplotlib.figure.Figure`).
- No one-letter variable names except i, j, k (also no `import x as L`).
- No commented-out code. Imports only at the top of files.
- pathlib, never os.path. Never catch bare `Exception`; catch specific exceptions.
- Never `warnings.filterwarnings("ignore")`.
- No data or model files in git (.csv, .json data, .ckpt, .onnx, .plan) — use DVC.
- Default GitHub Python .gitignore, extended with project paths.
- Repo name must not contain "mlops" or the course name.
- XGBoost-style mistake to avoid: inference must use the BEST checkpoint
  (`ModelCheckpoint.best_model_path`), not the last epoch.

## Deadline

Dec 23, 2026, 23:59 AoE. Commit to `main` regularly.
