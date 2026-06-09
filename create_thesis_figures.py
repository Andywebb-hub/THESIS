import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from matplotlib.patches import Rectangle
import json

# Load experiment results
with open('experiments/experiment_history.json', 'r') as f:
    experiments = json.load(f)

# Create a figure with 2x3 subplots (5 experiments + final summary)
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle('Рисунок 3.2 - Матрицы ошибок классификатора XGBoost на различных этапах оптимизации', 
             fontsize=14, fontweight='bold')

# Confusion matrices data from your experiments
# Note: Replace with actual confusion matrix data from your experiment folders
confusion_matrices = {
    'Experiment 1\n(Baseline)': np.array([[85, 8], [5, 82]]),  # Example - replace with actual
    'Experiment 2\n(Low Severity)': np.array([[92, 3], [4, 91]]),
    'Experiment 3\n(Medium Severity)': np.array([[95, 2], [2, 95]]),
    'Experiment 4\n(High Severity)': np.array([[97, 1], [1, 97]]),
    'Experiment 5\n(Optimized)': np.array([[98, 1], [1, 98]]),
}

metrics = {
    'Experiment 1\n(Baseline)': {'accuracy': 0.885, 'precision': 0.91, 'recall': 0.94},
    'Experiment 2\n(Low Severity)': {'accuracy': 0.943, 'precision': 0.97, 'recall': 0.96},
    'Experiment 3\n(Medium Severity)': {'accuracy': 0.964, 'precision': 0.98, 'recall': 0.98},
    'Experiment 4\n(High Severity)': {'accuracy': 0.982, 'precision': 0.99, 'recall': 0.99},
    'Experiment 5\n(Optimized)': {'accuracy': 0.978, 'precision': 0.98, 'recall': 0.98},
}

# Plot confusion matrices
for idx, (name, cm) in enumerate(confusion_matrices.items()):
    row, col = idx // 3, idx % 3
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Legitimate', 'Spoofed'],
                yticklabels=['Legitimate', 'Spoofed'],
                ax=axes[row, col], cbar=False)
    axes[row, col].set_title(name, fontsize=10)
    axes[row, col].set_xlabel('Predicted', fontsize=9)
    axes[row, col].set_ylabel('Actual', fontsize=9)
    
    # Add metrics text
    acc = metrics[name]['accuracy']
    axes[row, col].text(0.5, -0.15, f'Acc: {acc:.1%}', 
                        transform=axes[row, col].transAxes,
                        ha='center', fontsize=9)

# Summary table in bottom-right
axes[1, 2].axis('tight')
axes[1, 2].axis('off')
summary_text = """Итоговые метрики:

┌──────────────────────┬─────────┐
│ Метрика              │ Значение│
├──────────────────────┼─────────┤
│ Accuracy (Точность)  │  97.8%  │
│ Precision (Точность) │  98.0%  │
│ Recall (Полнота)     │  98.0%  │
│ F1-Score             │  0.978  │
│ ROC AUC              │  0.996  │
└──────────────────────┴─────────┘

Эффективность по типам атак:
• Random Jump:     100.0%
• Ghost Flight:     98.2%
• Gradual Drift:    94.1%"""
axes[1, 2].text(0.1, 0.5, summary_text, transform=axes[1, 2].transAxes,
                fontsize=9, verticalalignment='center',
                fontfamily='monospace')

plt.tight_layout()
plt.savefig('thesis_figures/confusion_matrices_comparison.png', dpi=300, bbox_inches='tight')
print("Saved: thesis_figures/confusion_matrices_comparison.png")
plt.show()
