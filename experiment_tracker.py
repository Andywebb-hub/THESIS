"""
Experiment tracking system for thesis optimization documentation
Records all training attempts, parameters, and results
"""
import os
import json
import pandas as pd
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc, classification_report

class ExperimentTracker:
    """Track and visualize all training experiments"""
    
    def __init__(self, log_dir='experiments'):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self.experiments = []
        self.load_history()
    
    def load_history(self):
        """Load existing experiment history"""
        history_file = os.path.join(self.log_dir, 'experiment_history.json')
        if os.path.exists(history_file):
            with open(history_file, 'r') as f:
                self.experiments = json.load(f)
    
    def save_history(self):
        """Save experiment history"""
        history_file = os.path.join(self.log_dir, 'experiment_history.json')
        with open(history_file, 'w') as f:
            json.dump(self.experiments, f, indent=2)
    
    def log_experiment(self, name, params, results, notes=""):
        """Log a single experiment"""
        experiment = {
            'id': len(self.experiments) + 1,
            'name': name,
            'timestamp': datetime.now().isoformat(),
            'parameters': params,
            'results': {
                'accuracy': float(results.get('accuracy', 0)),
                'roc_auc': float(results.get('roc_auc', 0)),
                'precision': float(results.get('precision', 0)),
                'recall': float(results.get('recall', 0)),
                'f1_score': float(results.get('f1_score', 0))
            },
            'notes': notes
        }
        self.experiments.append(experiment)
        self.save_history()
        return experiment['id']
    
    def plot_experiment_comparison(self, save_path=None):
        """Plot comparison of all experiments"""
        if not self.experiments:
            print("No experiments to compare")
            return
        
        df = pd.DataFrame([e['results'] for e in self.experiments])
        df['experiment'] = [e['name'] for e in self.experiments]
        df['id'] = [e['id'] for e in self.experiments]
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # ROC AUC progression
        axes[0, 0].plot(df['id'], df['roc_auc'], 'bo-', linewidth=2, markersize=8)
        axes[0, 0].set_xlabel('Experiment Number')
        axes[0, 0].set_ylabel('ROC AUC')
        axes[0, 0].set_title('ROC AUC Progression')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].axhline(y=0.96, color='g', linestyle='--', label='Target (96%)')
        axes[0, 0].legend()
        
        # Accuracy progression
        axes[0, 1].plot(df['id'], df['accuracy'], 'ro-', linewidth=2, markersize=8)
        axes[0, 1].set_xlabel('Experiment Number')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].set_title('Accuracy Progression')
        axes[0, 1].grid(True, alpha=0.3)
        
        # F1 Score progression
        axes[1, 0].plot(df['id'], df['f1_score'], 'go-', linewidth=2, markersize=8)
        axes[1, 0].set_xlabel('Experiment Number')
        axes[1, 0].set_ylabel('F1 Score')
        axes[1, 0].set_title('F1 Score Progression')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Bar chart comparison
        x = np.arange(len(df))
        width = 0.25
        axes[1, 1].bar(x - width, df['accuracy'], width, label='Accuracy', color='red', alpha=0.7)
        axes[1, 1].bar(x, df['roc_auc'], width, label='ROC AUC', color='blue', alpha=0.7)
        axes[1, 1].bar(x + width, df['f1_score'], width, label='F1 Score', color='green', alpha=0.7)
        axes[1, 1].set_xlabel('Experiment Number')
        axes[1, 1].set_ylabel('Score')
        axes[1, 1].set_title('Performance Comparison')
        axes[1, 1].legend()
        axes[1, 1].set_xticks(x)
        axes[1, 1].set_xticklabels(df['id'])
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved comparison plot to {save_path}")
        
        plt.show()
    
    def plot_confusion_matrix(self, y_true, y_pred, experiment_name, save_path=None):
        """Plot confusion matrix for an experiment"""
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['Legitimate', 'Spoofed'],
                    yticklabels=['Legitimate', 'Spoofed'])
        plt.title(f'Confusion Matrix - {experiment_name}')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved confusion matrix to {save_path}")
        
        plt.show()
        return cm
    
    def plot_roc_curve(self, y_true, y_pred_proba, experiment_name, save_path=None):
        """Plot ROC curve for an experiment"""
        fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, 'b-', linewidth=2, label=f'ROC (AUC = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], 'r--', label='Random Classifier')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve - {experiment_name}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved ROC curve to {save_path}")
        
        plt.show()
        return fpr, tpr, roc_auc
    
    def generate_thesis_table(self):
        """Generate LaTeX table of experiment results for thesis"""
        if not self.experiments:
            return "No experiments to report"
        
        df = pd.DataFrame([{
            'Exp.': e['id'],
            'Name': e['name'][:30],
            'Accuracy': f"{e['results']['accuracy']:.3f}",
            'ROC AUC': f"{e['results']['roc_auc']:.3f}",
            'Precision': f"{e['results']['precision']:.3f}",
            'Recall': f"{e['results']['recall']:.3f}",
            'F1': f"{e['results']['f1_score']:.3f}"
        } for e in self.experiments])
        
        # Generate LaTeX table
        latex = "\\begin{table}[htbp]\n\\centering\n"
        latex += "\\caption{Experimental Results for Spoofing Detection}\n"
        latex += "\\label{tab:experiment_results}\n"
        latex += "\\begin{tabular}{|c|l|c|c|c|c|c|}\n"
        latex += "\\hline\n"
        latex += "\\textbf{Exp.} & \\textbf{Experiment Name} & \\textbf{Accuracy} & \\textbf{ROC AUC} & \\textbf{Precision} & \\textbf{Recall} & \\textbf{F1} \\\\\n"
        latex += "\\hline\n"
        
        for _, row in df.iterrows():
            latex += f"{row['Exp.']} & {row['Name']} & {row['Accuracy']} & {row['ROC AUC']} & {row['Precision']} & {row['Recall']} & {row['F1']} \\\\\n"
            latex += "\\hline\n"
        
        latex += "\\end{tabular}\n\\end{table}"
        
        # Save to file
        with open(os.path.join(self.log_dir, 'thesis_table.tex'), 'w') as f:
            f.write(latex)
        
        print(f"LaTeX table saved to {os.path.join(self.log_dir, 'thesis_table.tex')}")
        return latex
    
    def generate_summary_report(self):
        """Generate a summary report of all experiments"""
        if not self.experiments:
            return
        
        df = pd.DataFrame([{
            'Experiment': e['id'],
            'Name': e['name'],
            'Date': e['timestamp'][:10],
            'ROC AUC': e['results']['roc_auc'],
            'Accuracy': e['results']['accuracy'],
            'F1 Score': e['results']['f1_score']
        } for e in self.experiments])
        
        best_idx = df['ROC AUC'].idxmax()
        best_exp = df.iloc[best_idx]
        
        report = f"""
========================================
EXPERIMENT SUMMARY REPORT
========================================

Total Experiments: {len(self.experiments)}

Best Experiment:
  - ID: {best_exp['Experiment']}
  - Name: {best_exp['Name']}
  - ROC AUC: {best_exp['ROC AUC']:.3f}
  - Accuracy: {best_exp['Accuracy']:.3f}
  - F1 Score: {best_exp['F1 Score']:.3f}

Progression:
  - First ROC AUC: {df['ROC AUC'].iloc[0]:.3f}
  - Best ROC AUC: {best_exp['ROC AUC']:.3f}
  - Improvement: {(best_exp['ROC AUC'] - df['ROC AUC'].iloc[0])*100:.1f}%

========================================
"""
        print(report)
        
        # Save report
        with open(os.path.join(self.log_dir, 'summary_report.txt'), 'w') as f:
            f.write(report)
        
        return report
