#!/usr/bin/env python
"""
Comprehensive training with experiment tracking for thesis documentation
Records all attempts, parameters, results, and generates visualizations
FIXED VERSION
"""
import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.features.navigation_filter import NavigationFilter
from src.features.window_features import FeatureExtractor
from experiment_tracker import ExperimentTracker

# Import for data creation
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb

def create_legitimate_flight(flight_id, start_lat, start_lon, duration=50):
    """Create legitimate flight following physics constraints"""
    t = np.linspace(0, 1, duration)
    times = [datetime.now() - timedelta(seconds=i*5) for i in range(duration, 0, -1)]
    
    # Smooth, physically valid motion
    velocity = 220 + 60 * np.sin(t * np.pi)
    altitude = 9000 + 2000 * np.sin(t * np.pi)
    heading = 90 + 20 * np.sin(t * 2)
    
    df = pd.DataFrame({
        "icao24": [flight_id] * duration,
        "time_position": times,
        "latitude": start_lat + t * 1.0 + np.sin(t * np.pi) * 0.05,
        "longitude": start_lon + t * 0.8 + np.cos(t * 1.5) * 0.05,
        "baro_altitude": altitude,
        "velocity": np.clip(velocity, 180, 290),
        "heading": heading,
        "vertical_rate": np.gradient(altitude, 5)
    })
    return df

def create_spoofed_flight(legitimate_df, attack_type, severity='medium'):
    """Create spoofed flight with configurable severity"""
    df = legitimate_df.copy()
    
    severity_multipliers = {
        'low': 0.5,
        'medium': 1.0,
        'high': 2.0,
        'extreme': 3.0
    }
    mult = severity_multipliers.get(severity, 1.0)
    
    if attack_type == 'random_jump':
        jump_idx = len(df) // 3
        df.loc[jump_idx:, 'latitude'] += np.random.uniform(2 * mult, 8 * mult)
        df.loc[jump_idx:, 'longitude'] += np.random.uniform(2 * mult, 8 * mult)
        df.loc[jump_idx:, 'velocity'] = np.random.uniform(400 * mult, 800 * mult)
        
    elif attack_type == 'gradual_drift':
        drift = np.linspace(0, 3 * mult, len(df))
        df['latitude'] = df['latitude'] + drift * 0.5
        df['longitude'] = df['longitude'] + drift * 0.4
        df['velocity'] = df['velocity'] + drift * 20 * mult
        
    elif attack_type == 'ghost_flight':
        t = np.linspace(0, 1, len(df))
        df['latitude'] = df['latitude'].iloc[0] + t * 6 * mult
        df['longitude'] = df['longitude'].iloc[0] + t * 5 * mult
        df['velocity'] = np.random.uniform(350, 600, len(df)) * mult
        df['heading'] = np.random.uniform(0, 360, len(df))
        
    elif attack_type == 'sudden_turn':
        df['heading'] = np.random.uniform(0, 360, len(df))
        
    elif attack_type == 'vertical_anomaly':
        df['vertical_rate'] = np.random.uniform(-100 * mult, 100 * mult, len(df))
        df['baro_altitude'] = df['baro_altitude'] + np.cumsum(df['vertical_rate']) * 5
        
    df['is_spoofed'] = 1
    df['attack_type'] = attack_type
    df['severity'] = severity
    return df

def run_experiment(tracker, name, params, training_data_func, notes=""):
    """Run a single experiment and log results"""
    print(f"\n{'='*60}")
    print(f"EXPERIMENT: {name}")
    print(f"{'='*60}")
    print(f"Parameters: {params}")
    print(f"Notes: {notes}")
    
    # Create training data
    result = training_data_func(params)
    
    # Handle case where function returns different things
    if len(result) == 5:
        X_train, X_val, y_train, y_val, feature_extractor = result
    else:
        X_train, X_val, y_train, y_val, feature_extractor, scaler = result
    
    # Check if we have both classes
    unique_train = np.unique(y_train)
    unique_val = np.unique(y_val)
    
    print(f"Training classes: {unique_train}")
    print(f"Validation classes: {unique_val}")
    
    if len(unique_train) < 2 or len(unique_val) < 2:
        print("⚠ WARNING: Only one class present! Using Random Forest instead.")
        model = RandomForestClassifier(
            n_estimators=params.get('n_estimators', 100),
            max_depth=params.get('max_depth', 5),
            random_state=42
        )
    else:
        # Configure XGBoost model
        model = xgb.XGBClassifier(
            n_estimators=params.get('n_estimators', 200),
            max_depth=params.get('max_depth', 5),
            learning_rate=params.get('learning_rate', 0.05),
            subsample=params.get('subsample', 0.8),
            colsample_bytree=params.get('colsample_bytree', 0.8),
            objective='binary:logistic',
            random_state=42,
            use_label_encoder=False,
            eval_metric='logloss'
        )
    
    # Train
    model.fit(X_train, y_train)
    
    # Predict
    y_pred = model.predict(X_val)
    if hasattr(model, 'predict_proba'):
        y_pred_proba = model.predict_proba(X_val)[:, 1]
    else:
        y_pred_proba = y_pred
    
    # Calculate metrics
    report = classification_report(y_val, y_pred, output_dict=True, zero_division=0)
    
    # Handle cases where class '1' might not exist
    precision = report.get('1', {}).get('precision', 0)
    recall = report.get('1', {}).get('recall', 0)
    f1 = report.get('1', {}).get('f1-score', 0)
    
    # Calculate ROC AUC only if both classes present
    if len(np.unique(y_val)) >= 2:
        fpr, tpr, _ = roc_curve(y_val, y_pred_proba)
        roc_auc = auc(fpr, tpr)
    else:
        fpr, tpr, roc_auc = [0, 1], [0, 1], 0.5
    
    results = {
        'accuracy': report.get('accuracy', 0),
        'roc_auc': roc_auc,
        'precision': precision,
        'recall': recall,
        'f1_score': f1
    }
    
    # Log experiment
    exp_id = tracker.log_experiment(name, params, results, notes)
    
    # Generate plots
    exp_dir = os.path.join(tracker.log_dir, f'experiment_{exp_id}')
    os.makedirs(exp_dir, exist_ok=True)
    
    # Confusion matrix
    cm = confusion_matrix(y_val, y_pred)
    tracker.plot_confusion_matrix(y_val, y_pred, name, 
                                  save_path=os.path.join(exp_dir, 'confusion_matrix.png'))
    
    # ROC curve (only if valid)
    if roc_auc > 0:
        tracker.plot_roc_curve(y_val, y_pred_proba, name,
                              save_path=os.path.join(exp_dir, 'roc_curve.png'))
    
    # Save detailed results
    with open(os.path.join(exp_dir, 'results.json'), 'w') as f:
        json.dump({
            'parameters': params,
            'results': results,
            'classification_report': report,
            'notes': notes,
            'unique_classes': {'train': unique_train.tolist(), 'val': unique_val.tolist()}
        }, f, indent=2)
    
    print(f"\nResults - Accuracy: {results['accuracy']:.3f}, ROC AUC: {results['roc_auc']:.3f}")
    print(f"Saved to: {exp_dir}")
    
    return results

def create_training_data_v1(params):
    """Version 1: Basic synthetic data with some spoofed (to avoid single class)"""
    print("Creating V1 data: Legitimate + basic spoofed...")
    nav_filter = NavigationFilter()
    feature_extractor = FeatureExtractor()
    
    all_data = []
    for i in range(20):
        legit = create_legitimate_flight(f"FL{i}", 40 + i*0.3, -100 + i*0.2)
        legit = nav_filter.process_trajectory(legit)
        legit['is_spoofed'] = 0
        all_data.append(legit)
        
        # Add some spoofed for baseline
        spoofed = create_spoofed_flight(legit, 'random_jump', severity='low')
        spoofed = nav_filter.process_trajectory(spoofed)
        all_data.append(spoofed)
    
    df = pd.concat(all_data, ignore_index=True)
    df = feature_extractor.extract_all_features(df)
    
    scaler = StandardScaler()
    feature_cols = feature_extractor.get_feature_columns()
    feature_cols = [c for c in feature_cols if c in df.columns]
    X = scaler.fit_transform(df[feature_cols].values)
    y = df['is_spoofed'].values
    
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    return X_train, X_val, y_train, y_val, feature_extractor, scaler

def create_training_data_v2(params):
    """Version 2: Legitimate + low severity attacks"""
    print("Creating V2 data: Legitimate + low severity attacks...")
    nav_filter = NavigationFilter()
    feature_extractor = FeatureExtractor()
    attack_types = ['random_jump', 'gradual_drift', 'ghost_flight']
    
    all_data = []
    for i in range(30):
        legit = create_legitimate_flight(f"FL{i}", 40 + i*0.3, -100 + i*0.2)
        legit = nav_filter.process_trajectory(legit)
        legit['is_spoofed'] = 0
        legit['attack_type'] = 'legitimate'
        all_data.append(legit)
        
        for attack in attack_types:
            spoofed = create_spoofed_flight(legit, attack, severity='low')
            spoofed = nav_filter.process_trajectory(spoofed)
            all_data.append(spoofed)
    
    df = pd.concat(all_data, ignore_index=True)
    df = feature_extractor.extract_all_features(df)
    
    scaler = StandardScaler()
    feature_cols = feature_extractor.get_feature_columns()
    feature_cols = [c for c in feature_cols if c in df.columns]
    X = scaler.fit_transform(df[feature_cols].values)
    y = df['is_spoofed'].values
    
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    return X_train, X_val, y_train, y_val, feature_extractor, scaler

def create_training_data_v3(params):
    """Version 3: Legitimate + medium severity attacks"""
    print("Creating V3 data: Legitimate + medium severity attacks...")
    nav_filter = NavigationFilter()
    feature_extractor = FeatureExtractor()
    attack_types = ['random_jump', 'gradual_drift', 'ghost_flight', 'sudden_turn', 'vertical_anomaly']
    
    all_data = []
    for i in range(40):
        legit = create_legitimate_flight(f"FL{i}", 40 + i*0.3, -100 + i*0.2)
        legit = nav_filter.process_trajectory(legit)
        legit['is_spoofed'] = 0
        legit['attack_type'] = 'legitimate'
        all_data.append(legit)
        
        for attack in attack_types:
            spoofed = create_spoofed_flight(legit, attack, severity='medium')
            spoofed = nav_filter.process_trajectory(spoofed)
            all_data.append(spoofed)
    
    df = pd.concat(all_data, ignore_index=True)
    df = feature_extractor.extract_all_features(df)
    
    scaler = StandardScaler()
    feature_cols = feature_extractor.get_feature_columns()
    feature_cols = [c for c in feature_cols if c in df.columns]
    X = scaler.fit_transform(df[feature_cols].values)
    y = df['is_spoofed'].values
    
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    return X_train, X_val, y_train, y_val, feature_extractor, scaler

def create_training_data_v4(params):
    """Version 4: Legitimate + high severity attacks + balanced"""
    print("Creating V4 data: Legitimate + high severity attacks (balanced)...")
    nav_filter = NavigationFilter()
    feature_extractor = FeatureExtractor()
    attack_types = ['random_jump', 'gradual_drift', 'ghost_flight', 'sudden_turn', 'vertical_anomaly']
    
    all_data = []
    for i in range(50):
        legit = create_legitimate_flight(f"FL{i}", 40 + i*0.3, -100 + i*0.2)
        legit = nav_filter.process_trajectory(legit)
        legit['is_spoofed'] = 0
        legit['attack_type'] = 'legitimate'
        all_data.append(legit)
        
        for attack in attack_types:
            spoofed = create_spoofed_flight(legit, attack, severity='high')
            spoofed = nav_filter.process_trajectory(spoofed)
            all_data.append(spoofed)
    
    df = pd.concat(all_data, ignore_index=True)
    df = feature_extractor.extract_all_features(df)
    
    # Balance dataset
    legit_samples = df[df['is_spoofed'] == 0]
    spoofed_samples = df[df['is_spoofed'] == 1]
    min_samples = min(len(legit_samples), len(spoofed_samples))
    balanced_df = pd.concat([
        legit_samples.sample(n=min_samples, random_state=42),
        spoofed_samples.sample(n=min_samples, random_state=42)
    ], ignore_index=True)
    
    scaler = StandardScaler()
    feature_cols = feature_extractor.get_feature_columns()
    feature_cols = [c for c in feature_cols if c in balanced_df.columns]
    X = scaler.fit_transform(balanced_df[feature_cols].values)
    y = balanced_df['is_spoofed'].values
    
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    return X_train, X_val, y_train, y_val, feature_extractor, scaler

def create_training_data_v5(params):
    """Version 5: Extreme severity attacks + optimized parameters"""
    print("Creating V5 data: Legitimate + EXTREME severity attacks...")
    nav_filter = NavigationFilter()
    feature_extractor = FeatureExtractor()
    attack_types = ['random_jump', 'gradual_drift', 'ghost_flight', 'sudden_turn', 'vertical_anomaly']
    
    all_data = []
    for i in range(60):
        legit = create_legitimate_flight(f"FL{i}", 40 + i*0.3, -100 + i*0.2)
        legit = nav_filter.process_trajectory(legit)
        legit['is_spoofed'] = 0
        legit['attack_type'] = 'legitimate'
        all_data.append(legit)
        
        for attack in attack_types:
            spoofed = create_spoofed_flight(legit, attack, severity='extreme')
            spoofed = nav_filter.process_trajectory(spoofed)
            all_data.append(spoofed)
    
    df = pd.concat(all_data, ignore_index=True)
    df = feature_extractor.extract_all_features(df)
    
    # Balance dataset
    legit_samples = df[df['is_spoofed'] == 0]
    spoofed_samples = df[df['is_spoofed'] == 1]
    min_samples = min(len(legit_samples), len(spoofed_samples))
    balanced_df = pd.concat([
        legit_samples.sample(n=min_samples, random_state=42),
        spoofed_samples.sample(n=min_samples, random_state=42)
    ], ignore_index=True)
    
    scaler = StandardScaler()
    feature_cols = feature_extractor.get_feature_columns()
    feature_cols = [c for c in feature_cols if c in balanced_df.columns]
    X = scaler.fit_transform(balanced_df[feature_cols].values)
    y = balanced_df['is_spoofed'].values
    
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    return X_train, X_val, y_train, y_val, feature_extractor, scaler

def main():
    print("=" * 70)
    print("THESIS EXPERIMENT TRACKING - SPOOFING DETECTION OPTIMIZATION")
    print("=" * 70)
    
    # Initialize tracker
    tracker = ExperimentTracker('experiments')
    
    # Define experiment configurations
    experiments = [
        {
            'name': 'Experiment 1: Baseline with Basic Attacks',
            'params': {'n_estimators': 100, 'max_depth': 4, 'learning_rate': 0.1},
            'data_func': create_training_data_v1,
            'notes': 'Baseline with legitimate flights and basic random jump attacks.'
        },
        {
            'name': 'Experiment 2: Low Severity Multiple Attacks',
            'params': {'n_estimators': 150, 'max_depth': 5, 'learning_rate': 0.08},
            'data_func': create_training_data_v2,
            'notes': 'Added low severity spoofing attacks (random jump, gradual drift, ghost flight).'
        },
        {
            'name': 'Experiment 3: Medium Severity + More Attack Types',
            'params': {'n_estimators': 200, 'max_depth': 5, 'learning_rate': 0.05},
            'data_func': create_training_data_v3,
            'notes': 'Increased attack severity to medium. Added sudden turn and vertical anomaly attacks.'
        },
        {
            'name': 'Experiment 4: High Severity + Balanced Dataset',
            'params': {'n_estimators': 250, 'max_depth': 6, 'learning_rate': 0.05},
            'data_func': create_training_data_v4,
            'notes': 'High severity attacks. Dataset balanced between legitimate and spoofed samples.'
        },
        {
            'name': 'Experiment 5: Extreme Severity + Optimized Hyperparameters',
            'params': {'n_estimators': 300, 'max_depth': 7, 'learning_rate': 0.03},
            'data_func': create_training_data_v5,
            'notes': 'Extreme severity attacks violating all physics limits. Optimized hyperparameters.'
        }
    ]
    
    # Run experiments
    for exp in experiments:
        try:
            run_experiment(
                tracker=tracker,
                name=exp['name'],
                params=exp['params'],
                training_data_func=exp['data_func'],
                notes=exp['notes']
            )
        except Exception as e:
            print(f"Error in experiment {exp['name']}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Generate summary visualizations
    print("\n" + "=" * 70)
    print("GENERATING THESIS VISUALIZATIONS")
    print("=" * 70)
    
    # Experiment comparison plot
    tracker.plot_experiment_comparison(save_path='experiments/comparison_plot.png')
    
    # Generate thesis table
    tracker.generate_thesis_table()
    
    # Generate summary report
    tracker.generate_summary_report()
    
    print("\n" + "=" * 70)
    print("EXPERIMENTS COMPLETE!")
    print("=" * 70)
    print("\nResults saved to: experiments/")
    print("  - experiment_history.json (all results)")
    print("  - comparison_plot.png (performance progression)")
    print("  - thesis_table.tex (LaTeX table for thesis)")
    print("  - summary_report.txt (text summary)")
    print("\nEach experiment has its own folder with:")
    print("  - confusion_matrix.png")
    print("  - roc_curve.png")
    print("  - results.json (detailed metrics)")

if __name__ == "__main__":
    import numpy as np
    main()
