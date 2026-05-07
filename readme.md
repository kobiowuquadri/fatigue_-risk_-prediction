# Fatigue Risk Prediction System

AI-powered healthcare application for predicting fatigue risk from wearable health data using a neural network.

## Project Overview

This project processes six months of daily wearable health data, creates fatigue-risk labels, trains a neural network classifier, evaluates model performance, and provides a simple browser-based healthcare interface.

The prediction classes are:

- Low risk
- Medium risk
- High risk

## Project Structure

```text
fatigue_ risk_ prediction/
|-- app/
|   `-- healthcare_app.html
|-- data/
|   `-- wearables_health_6mo_daily.csv
|-- outputs/
|   `-- generated models, metrics, arrays, and charts
|-- scripts/
|   |-- exploration.py
|   |-- target_creation.py
|   |-- preprocessing.py
|   |-- neural_network.py
|   `-- evaluation.py
|-- requirements.txt
|-- run_all.py
`-- readme.md
```

## Requirements

- Python 3.8 or newer
- pip
- A local copy of `wearables_health_6mo_daily.csv` in the `data/` folder

Install the Python dependencies from `requirements.txt`:

```bash
pip install -r requirements.txt
```

Main packages used:

- pandas
- numpy
- tensorflow
- scikit-learn
- matplotlib
- seaborn

## Setup

Create and activate a virtual environment:

```bash
python -m venv venv
```

Windows PowerShell:

```bash
venv\Scripts\Activate.ps1
```

Command Prompt:

```bash
venv\Scripts\activate.bat
```

macOS or Linux:

```bash
source venv/bin/activate
```

Then install dependencies:

```bash
pip install -r requirements.txt
```

## Dataset

Place the dataset at:

```text
data/wearables_health_6mo_daily.csv
```

The pipeline expects this exact filename.

## Running the Full Pipeline

Run all five steps with:

```bash
python run_all.py
```

The script checks that the dataset exists, asks for confirmation, then runs each stage in order.

## Running Each Step Manually

You can also run the pipeline one script at a time:

```bash
python scripts/exploration.py
python scripts/target_creation.py
python scripts/preprocessing.py
python scripts/neural_network.py
python scripts/evaluation.py
```

## Pipeline Steps

| Step | Script | Purpose | Main Outputs |
| --- | --- | --- | --- |
| 1 | `scripts/exploration.py` | Explore and visualize the raw wearable dataset | Exploration charts |
| 2 | `scripts/target_creation.py` | Create fatigue-risk labels | `wearables_with_fatigue.csv` |
| 3 | `scripts/preprocessing.py` | Prepare features, scale data, and split train/validation/test sets | `.npy` arrays, scaler, label encoder |
| 4 | `scripts/neural_network.py` | Train the neural network classifier | `fatigue_model.keras`, training charts |
| 5 | `scripts/evaluation.py` | Evaluate model performance on the test set | Confusion matrix, metrics, prediction files |

Estimated runtime: 10 to 15 minutes, depending on your machine.

## Generated Files

After a successful run, the `outputs/` folder may contain files such as:

```text
outputs/
|-- wearables_with_fatigue.csv
|-- X_train_scaled.npy
|-- X_val_scaled.npy
|-- X_test_scaled.npy
|-- y_train.npy
|-- y_val.npy
|-- y_test.npy
|-- fatigue_model.keras
|-- scaler.pkl
|-- label_encoder.pkl
|-- evaluation_results.pkl
|-- y_pred.npy
|-- y_pred_proba.npy
|-- confusion_matrix.png
|-- class_distribution.png
|-- confidence_analysis.png
`-- training_curves.png
```

Some older generated files may also appear if the pipeline has been run with previous script versions.

## Healthcare App

Open the HTML app in a browser:

```text
app/healthcare_app.html
```

The app presents a healthcare-style interface for fatigue-risk prediction, including risk levels, confidence information, alerts, and recommendations.

## Troubleshooting

### PowerShell blocks virtual environment activation

Run this once in PowerShell:

```bash
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

Then activate the virtual environment again:

```bash
venv\Scripts\Activate.ps1
```

### ModuleNotFoundError

Make sure your virtual environment is active, then reinstall dependencies:

```bash
pip install -r requirements.txt
```

### Dataset not found

Check that the file exists at:

```text
data/wearables_health_6mo_daily.csv
```

The filename must match exactly.

### Evaluation cannot load the model

Run the training step before evaluation:

```bash
python scripts/neural_network.py
python scripts/evaluation.py
```

The evaluation script expects:

```text
outputs/fatigue_model.keras
```

## Submission Checklist

- [ ] Python dependencies installed
- [ ] Dataset placed in `data/`
- [ ] All five scripts run successfully
- [ ] Trained model generated in `outputs/`
- [ ] Evaluation results generated
- [ ] Healthcare app opens in the browser
- [ ] README included with the project
