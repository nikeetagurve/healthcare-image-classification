"""Local MLflow experiment tracking using SQLite."""

from pathlib import Path
import mlflow

EXPERIMENT_NAME = "Brain-Tumor-MRI-Classification"


def configure_tracking(project_root):
    """Configure a local SQLite-backed MLflow experiment store."""
    tracking_dir = Path(project_root) / "mlruns"
    tracking_dir.mkdir(parents=True, exist_ok=True)

    database_path = tracking_dir / "mlflow.db"
    tracking_uri = f"sqlite:///{database_path.resolve()}"

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)

    return tracking_uri
