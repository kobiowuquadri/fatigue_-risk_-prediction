"""
Step 5: Model Evaluation
Comprehensive evaluation of the trained model on my project   
"""

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.metrics import precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import pickle  

OUTPUT_DIR = Path('outputs')

print("="*70)
print("STEP 5: MODEL EVALUATION")
print("="*70)

print("\nLoading model and test data...")
try:
    # Load the trained Keras model
    model = tf.keras.models.load_model(OUTPUT_DIR / 'fatigue_model.keras')
    
    X_test = np.load(OUTPUT_DIR / 'X_test_scaled.npy') 
    y_test = np.load(OUTPUT_DIR / 'y_test.npy')

    with open(OUTPUT_DIR / 'label_encoder.pkl', 'rb') as f:
        label_encoder = pickle.load(f)

    class_names = label_encoder.classes_
    print(f" Loaded successfully")
    print(f"   Test samples: {len(X_test):,}")
    print(f"   Classes: {class_names}")

except FileNotFoundError as e:
    print(f" Error loading files: {e}")
    print("Please ensure Step 3 and Step 4 ran successfully.")
    exit(1)
except Exception as e:
    print(f" An error occurred: {e}")
    exit(1)

# Generate predictions
print(f"\n{'='*70}")
print("GENERATING PREDICTIONS")
print(f"{'='*70}")

y_pred_proba = model.predict(X_test, verbose=0)
y_pred = np.argmax(y_pred_proba, axis=1)
print(" Predictions generated")

# Overall metrics
print(f"\n{'='*70}")
print("OVERALL PERFORMANCE METRICS")
print(f"{'='*70}")

test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"Test Accuracy:  {test_acc*100:.2f}%")
print(f"Test Loss:      {test_loss:.4f}")

# Calculate weighted metrics
precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

print(f"\nWeighted Precision: {precision*100:.2f}%")
print(f"Weighted Recall:    {recall*100:.2f}%")
print(f"Weighted F1-Score:  {f1*100:.2f}%")

###### --------------------------------------------------
# METRICS VISUALISATION (Accuracy, Precision, Recall, F1)
###### --------------------------------------------------

metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1-score']
metrics_values = [test_acc, precision, recall, f1]

plt.figure(figsize=(8, 5))
bars = plt.bar(metrics_names, metrics_values)

plt.ylim(0, 1)
plt.ylabel('Score')
plt.title('Overall Model Performance Metrics')

for bar, value in zip(bars, metrics_values):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        value + 0.02,
        f"{value*100:.1f}%",
        ha='center',
        fontsize=11
    )

plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'performance_metrics.png', dpi=120)
plt.close()

# Classification report
print(f"\n{'='*70}")
print("DETAILED CLASSIFICATION REPORT")
print(f"{'='*70}")
print(classification_report(y_test, y_pred, target_names=class_names, digits=4, zero_division=0))

# Confusion matrix
print(f"\n{'='*70}")
print("CONFUSION MATRIX")
print(f"{'='*70}")

cm = confusion_matrix(y_test, y_pred)
print(cm)

# Visualize confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Raw counts
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=class_names, yticklabels=class_names,
            cbar_kws={'label': 'Count'}, ax=axes[0], 
            annot_kws={'size': 14, 'weight': 'bold'})
axes[0].set_xlabel('Predicted Label', fontsize=12, fontweight='bold')
axes[0].set_ylabel('True Label', fontsize=12, fontweight='bold')
axes[0].set_title('Confusion Matrix - Raw Counts', fontsize=14, fontweight='bold')

# Normalized
# Handle division by zero if a class has no samples
row_sums = cm.sum(axis=1)[:, np.newaxis]
with np.errstate(divide='ignore', invalid='ignore'):
    cm_normalized = cm.astype('float') / row_sums
    cm_normalized = np.nan_to_num(cm_normalized)

sns.heatmap(cm_normalized, annot=True, fmt='.2%', cmap='RdYlGn_r',
            xticklabels=class_names, yticklabels=class_names,
            cbar_kws={'label': 'Percentage'}, ax=axes[1],
            annot_kws={'size': 14, 'weight': 'bold'})
axes[1].set_xlabel('Predicted Label', fontsize=12, fontweight='bold')
axes[1].set_ylabel('True Label', fontsize=12, fontweight='bold')
axes[1].set_title('Confusion Matrix - Normalized', fontsize=14, fontweight='bold')

plt.tight_layout()
output_path = OUTPUT_DIR / 'confusion_matrix.png'
plt.savefig(output_path, dpi=100, bbox_inches='tight')
print(f"\n Confusion matrix saved: {output_path}")

# Per-class analysis
print(f"\n{'='*70}")
print("PER-CLASS PERFORMANCE")
print(f"{'='*70}")

for i, class_name in enumerate(class_names):
    class_samples = np.sum(y_test == i)
    class_correct = np.sum((y_test == i) & (y_pred == i))
    class_accuracy = (class_correct / class_samples) * 100 if class_samples > 0 else 0
    
    class_precision = precision_score(y_test == i, y_pred == i, zero_division=0) * 100
    class_recall = recall_score(y_test == i, y_pred == i, zero_division=0) * 100
    
    print(f"\n{class_name} Risk:")
    print(f"  Total samples:      {class_samples:,}")
    print(f"  Correctly predicted: {class_correct:,}")
    print(f"  Class accuracy:     {class_accuracy:.2f}%")
    print(f"  Precision:          {class_precision:.2f}%")
    print(f"  Recall:             {class_recall:.2f}%")

# Confidence analysis
print(f"\n{'='*70}")
print("PREDICTION CONFIDENCE ANALYSIS")
print(f"{'='*70}")

max_proba = np.max(y_pred_proba, axis=1)
avg_confidence = np.mean(max_proba) * 100

print(f"Average confidence: {avg_confidence:.2f}%")
print(f"Min confidence: {np.min(max_proba)*100:.2f}%")
print(f"Max confidence: {np.max(max_proba)*100:.2f}%")

# Confidence visualization
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Histogram
axes[0].hist(max_proba, bins=50, color='skyblue', edgecolor='black', alpha=0.7)
axes[0].set_xlabel('Prediction Confidence', fontsize=12)
axes[0].set_ylabel('Frequency', fontsize=12)
axes[0].set_title('Confidence Distribution', fontsize=14, fontweight='bold')
axes[0].axvline(avg_confidence/100, color='red', linestyle='--', linewidth=2, 
                label=f'Mean: {avg_confidence:.2f}%')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Box plot by class
confidence_by_class = [max_proba[y_pred == i] for i in range(len(class_names))]
# This filter out empty lists to avoid plotting errors
confidence_by_class = [c if len(c) > 0 else [] for c in confidence_by_class]

bp = axes[1].boxplot(confidence_by_class, tick_labels=class_names, patch_artist=True)
for patch, color in zip(bp['boxes'], ['red', 'green', 'orange']):
    patch.set_facecolor(color)
    patch.set_alpha(0.6)
axes[1].set_ylabel('Prediction Confidence', fontsize=12)
axes[1].set_xlabel('Predicted Class', fontsize=12)
axes[1].set_title('Confidence by Class', fontsize=14, fontweight='bold')
axes[1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
output_path = OUTPUT_DIR / 'confidence_analysis.png'
plt.savefig(output_path, dpi=100, bbox_inches='tight')
print(f"\n Confidence analysis saved: {output_path}")

# Sample predictions
print(f"\n{'='*70}")
print("SAMPLE PREDICTIONS (Random 10)")
print(f"{'='*70}")

sample_indices = np.random.choice(len(y_test), min(10, len(y_test)), replace=False)

for idx in sample_indices:
    true_label = class_names[y_test[idx]]
    pred_label = class_names[y_pred[idx]]
    confidence = y_pred_proba[idx][y_pred[idx]] * 100
    
    status = "YES" if y_test[idx] == y_pred[idx] else "NO"
    
    print(f"Sample {idx:5d}: True={true_label:7s} | Pred={pred_label:7s} | "
          f"Conf={confidence:5.1f}% | {status}")

# Save results
results = {
    'test_accuracy': test_acc,
    'test_loss': test_loss,
    'precision': precision,
    'recall': recall,
    'f1_score': f1,
    'confusion_matrix': cm,
    'class_names': class_names,
    'avg_confidence': avg_confidence
}

#  saved results using pickle
with open(OUTPUT_DIR / 'evaluation_results.pkl', 'wb') as f:
    pickle.dump(results, f)

# Save predictions for external analysis
np.save(OUTPUT_DIR / 'y_pred.npy', y_pred)
np.save(OUTPUT_DIR / 'y_pred_proba.npy', y_pred_proba)

print(f"\n{'='*70}")
print(" STEP 5 COMPLETE!")
print(f"{'='*70}")
print(f"\nFinal Test Accuracy: {test_acc*100:.2f}%")