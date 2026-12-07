# MLflow Experiment Tracking

## Overview
The project uses MLflow with a local SQLite backend to track brain tumor MRI classification experiments.

## Experiment
- Name: Brain-Tumor-MRI-Classification
- Backend: SQLite
- Database: mlruns/mlflow.db

## Parameters Logged
- Model architecture
- Batch size and epochs
- Learning rate
- Random seed
- Optimizer and loss function
- Pretrained model setting
- Backbone freezing setting
- Class weights
- Training device

## Metrics Logged Per Epoch
- Training loss
- Training accuracy
- Validation loss
- Validation accuracy
- Learning rate

## Artifacts
- Training history JSON
- Best model checkpoint

## View the Dashboard
Run:
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --host 127.0.0.1 --port 5000

Open http://127.0.0.1:5000 in a browser.

## Verification
A temporary SQLite experiment was created successfully.
Parameter logging and validation metric logging were verified.
