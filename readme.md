# Fatigue Risk Prediction System 🏥

AI-Powered Healthcare Application using Neural Networks

---

## 📋 Quick Start

### 1. Setup Project Structure

```bash
fatigue-prediction-project/
├── data/                               # Place your CSV here
├── scripts/                            # Python scripts (5 files)
├── outputs/                            # Generated files (auto-created)
├── app/                                # Web interface
├── requirements.txt
├── run_all.py
└── README.md
```

### 2. Install Dependencies

```bash
# Create virtual environment
python -m venv venv

# Activate it
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

# Install packages
pip install -r requirements.txt
```

### 3. Add Your Dataset

Place `wearables_health_6mo_daily.csv` in the `data/` folder

### 4. Run the Project

**Option A - Run all at once:**
```bash
python run_all.py
```

**Option B - Step by step:**
```bash
python scripts/step1_exploration.py
python scripts/step2_target_creation.py
python scripts/step3_preprocessing.py
python scripts/step4_neural_network.py
python scripts/step5_evaluation.py
```

### 5. View Results

- Check `outputs/` folder for generated files
- Open `app/healthcare_app.html` in browser

---

## 📊 What Each Script Does

| Script | Purpose | Time | Output |
|--------|---------|------|--------|
| step1_exploration.py | Data analysis | ~30s | data_exploration.png |
| step2_target_creation.py | Create labels | ~1min | wearables_with_fatigue.csv |
| step3_preprocessing.py | Feature engineering | ~1min | *.npy files |
| step4_neural_network.py | Train model | ~5-10min | model.keras |
| step5_evaluation.py | Evaluate performance | ~1min | confusion_matrix.png |

**Total Time: 10-15 minutes**

---

## 🎯 Expected Results

- **Test Accuracy:** 90-95%
- **Model:** 4-layer neural network
- **Features:** 30 input features
- **Classes:** Low/Medium/High risk

---

## 📁 Generated Files

After running, `outputs/` will contain:

```
outputs/
├── wearables_with_fatigue.csv          # Dataset with labels
├── X_train_scaled.npy                  # Training data
├── X_val_scaled.npy                    # Validation data
├── X_test_scaled.npy                   # Test data
├── y_train.npy, y_val.npy, y_test.npy  # Labels
├── fatigue_prediction_model.keras      # Trained model ⭐
├── scaler.pkl                          # Feature scaler
├── label_encoder.pkl                   # Label encoder
├── *.png                               # Visualizations
└── evaluation_results.pkl              # Metrics
```

---

## 🛠️ Troubleshooting

### Virtual Environment Not Activating

```bash
# Windows PowerShell - Run as Administrator
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser

# Then try again
venv\Scripts\Activate.ps1
```

### ModuleNotFoundError

```bash
# Make sure venv is activated (see: (venv) in terminal)
pip install -r requirements.txt
```

### Dataset Not Found

- Ensure CSV is in `data/` folder
- Check filename matches exactly: `wearables_health_6mo_daily.csv`

---

## 📱 Healthcare App

Open `app/healthcare_app.html` to see:
- Real-time risk prediction
- Alert system (Low/Medium/High)
- Personalized recommendations
- Confidence scores

---

## 🎓 For Submission

Include:
1. All Python scripts (5 files)
2. Training visualizations (.png files)
3. Confusion matrix
4. Healthcare app (HTML)
5. This README
6. Brief report explaining your approach

---

## ✅ Success Checklist

- [ ] Python 3.8+ installed
- [ ] Virtual environment created
- [ ] Dependencies installed
- [ ] CSV in data/ folder
- [ ] All 5 scripts run successfully
- [ ] Model accuracy > 85%
- [ ] Healthcare app works in browser

---

**Good luck with your project! 🚀**