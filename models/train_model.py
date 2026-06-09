"""
Train XGBoost model for spoofing detection
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SpoofingDetector:
    """
    XGBoost-based detector for ADS-B spoofing
    """
    
    def __init__(self, feature_extractor=None):
        self.model = None
        self.scaler = StandardScaler()
        self.feature_extractor = feature_extractor
        self.feature_columns = None
    
    def get_feature_columns(self):
        """Get feature columns from feature extractor"""
        if self.feature_extractor:
            return self.feature_extractor.get_feature_columns()
        return [
            "K_sogl", "K_mean", "K_std", "K_min", "K_max", "K_range",
            "K_low_count", "K_derivative", "velocity", "vertical_rate",
            "heading", "acceleration", "jerk", "vertical_acceleration",
            "velocity_smoothness", "altitude_smoothness"
        ]
    
    def prepare_data(self, df: pd.DataFrame) -> tuple:
        """
        Prepare features and labels for training
        
        Args:
            df: DataFrame with features and 'is_spoofed' column
        
        Returns:
            X_scaled, y: Scaled features and labels
        """
        self.feature_columns = self.get_feature_columns()
        
        # Ensure all feature columns exist
        missing_cols = set(self.feature_columns) - set(df.columns)
        if missing_cols:
            logger.warning(f"Missing columns: {missing_cols}")
            self.feature_columns = [col for col in self.feature_columns if col in df.columns]
        
        X = df[self.feature_columns].values
        y = df["is_spoofed"].values
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        return X_scaled, y
    
    def train(self, 
             df: pd.DataFrame,
             test_size: float = 0.2,
             hyperparameter_tuning: bool = False) -> dict:
        """
        Train XGBoost model
        
        Args:
            df: Training DataFrame with features and labels
            test_size: Validation set proportion
            hyperparameter_tuning: Whether to perform grid search
        
        Returns:
            Dictionary with training results
        """
        X, y = self.prepare_data(df)
        
        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        if hyperparameter_tuning:
            # Hyperparameter grid
            param_grid = {
                'max_depth': [3, 5, 7],
                'learning_rate': [0.01, 0.05, 0.1],
                'n_estimators': [100, 200, 300],
                'subsample': [0.8, 1.0],
                'colsample_bytree': [0.8, 1.0]
            }
            
            xgb_model = xgb.XGBClassifier(
                objective='binary:logistic',
                random_state=42,
                use_label_encoder=False
            )
            
            grid_search = GridSearchCV(
                xgb_model, param_grid, cv=5, scoring='f1', n_jobs=-1, verbose=1
            )
            grid_search.fit(X_train, y_train)
            
            self.model = grid_search.best_estimator_
            logger.info(f"Best parameters: {grid_search.best_params_}")
        else:
            # Default model
            self.model = xgb.XGBClassifier(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                objective='binary:logistic',
                random_state=42,
                use_label_encoder=False
            )
            self.model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = self.model.predict(X_val)
        y_pred_proba = self.model.predict_proba(X_val)[:, 1]
        
        # Metrics
        report = classification_report(y_val, y_pred, output_dict=True)
        cm = confusion_matrix(y_val, y_pred)
        
        # ROC and AUC
        fpr, tpr, _ = roc_curve(y_val, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        
        results = {
            'classification_report': report,
            'confusion_matrix': cm,
            'roc_auc': roc_auc,
            'fpr': fpr,
            'tpr': tpr,
            'feature_importance': self.model.feature_importances_
        }
        
        logger.info(f"Training completed. Validation accuracy: {report['accuracy']:.3f}")
        logger.info(f"ROC AUC: {roc_auc:.3f}")
        
        return results
    
    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """
        Predict on new data
        
        Args:
            df: DataFrame with features
        
        Returns:
            Predictions (0 or 1)
        """
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        # Ensure feature columns exist
        missing_cols = set(self.feature_columns) - set(df.columns)
        if missing_cols:
            logger.error(f"Missing columns: {missing_cols}")
            return np.zeros(len(df))
        
        X = df[self.feature_columns].values
        X_scaled = self.scaler.transform(X)
        
        return self.model.predict(X_scaled)
    
    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Get probability predictions"""
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        X = df[self.feature_columns].values
        X_scaled = self.scaler.transform(X)
        
        return self.model.predict_proba(X_scaled)[:, 1]
    
    def save(self, path: str):
        """Save model and scaler"""
        joblib.dump({
            'model': self.model,
            'scaler': self.scaler,
            'feature_columns': self.feature_columns
        }, path)
        logger.info(f"Model saved to {path}")
    
    def load(self, path: str):
        """Load model and scaler"""
        saved = joblib.load(path)
        self.model = saved['model']
        self.scaler = saved['scaler']
        self.feature_columns = saved['feature_columns']
        logger.info(f"Model loaded from {path}")
    
    def plot_results(self, results: dict, save_path: Optional[str] = None):
        """
        Plot training results: confusion matrix and ROC curve
        """
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Confusion matrix
        cm = results['confusion_matrix']
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0])
        axes[0].set_title('Confusion Matrix')
        axes[0].set_xlabel('Predicted')
        axes[0].set_ylabel('Actual')
        
        # ROC curve
        axes[1].plot(results['fpr'], results['tpr'], label=f'ROC (AUC = {results["roc_auc"]:.3f})')
        axes[1].plot([0, 1], [0, 1], 'k--', label='Random')
        axes[1].set_xlabel('False Positive Rate')
        axes[1].set_ylabel('True Positive Rate')
        axes[1].set_title('ROC Curve')
        axes[1].legend()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Plot saved to {save_path}")
        
        plt.show()
    
    def plot_feature_importance(self, results: dict, save_path: Optional[str] = None):
        """Plot feature importance"""
        importance_df = pd.DataFrame({
            'feature': self.feature_columns,
            'importance': results['feature_importance']
        }).sort_values('importance', ascending=False)
        
        plt.figure(figsize=(10, 6))
        plt.barh(importance_df['feature'][:15], importance_df['importance'][:15])
        plt.xlabel('Importance')
        plt.title('Top 15 Feature Importances')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()