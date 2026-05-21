import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import lightgbm as lgb
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

def load_data(data_dir='data/raw'):
    print("Loading data...")
    files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]
    dfs = []
    for f in files:
        df = pd.read_csv(os.path.join(data_dir, f))
        df['File_ID'] = f.split('_')[-1].split('.')[0]
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)

def preprocess_and_feature_engineering(df):
    print("Starting Preprocessing & Feature Engineering...")
    # 1. Smoothing (Moving Average) to remove noise
    sensor_cols = [c for c in df.columns if c not in ['Time', 'Recipe_Step', 'Fault_Label', 'File_ID']]
    
    # Sort by file and time
    df = df.sort_values(by=['File_ID', 'Time']).reset_index(drop=True)
    
    # 2. Feature Engineering: Rolling Window Statistics
    # We want to extract features over a window of 50 time steps
    window_size = 50
    df_features = df.copy()
    
    for col in sensor_cols:
        df_features[f'{col}_roll_mean'] = df.groupby('File_ID')[col].transform(lambda x: x.rolling(window_size, min_periods=1).mean())
        df_features[f'{col}_roll_std'] = df.groupby('File_ID')[col].transform(lambda x: x.rolling(window_size, min_periods=1).std().fillna(0))
        # Rate of change (derivative)
        df_features[f'{col}_diff'] = df.groupby('File_ID')[col].transform(lambda x: x.diff().fillna(0))
        
    print(f"Feature Engineering Complete. Total columns: {df_features.shape[1]}")
    return df_features

def build_model(df):
    print("Building Baseline LightGBM Model for Early Fault Detection...")
    # We want to predict if the current run will fail.
    # To prevent data leakage, we use only Recipe_Step >= 2 (Plasma Ignited)
    df_model = df[df['Recipe_Step'] >= 2].copy()
    
    features = [c for c in df_model.columns if c not in ['Time', 'Recipe_Step', 'Fault_Label', 'File_ID']]
    X = df_model[features]
    y = df_model['Fault_Label']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print(f"Training on {len(X_train)} samples, Testing on {len(X_test)} samples.")
    
    clf = lgb.LGBMClassifier(n_estimators=100, learning_rate=0.05, random_state=42)
    clf.fit(X_train, y_train)
    
    # Evaluation
    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"Model Accuracy: {acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, preds))
    
    # Feature Importance
    importance = clf.feature_importances_
    imp_df = pd.DataFrame({'Feature': features, 'Importance': importance}).sort_values(by='Importance', ascending=False)
    
    plt.figure(figsize=(10, 8))
    sns.barplot(x='Importance', y='Feature', data=imp_df.head(15), palette='viridis')
    plt.title('Top 15 Important Features for Fault Detection')
    plt.tight_layout()
    
    os.makedirs('models', exist_ok=True)
    os.makedirs('outputs', exist_ok=True)
    plt.savefig('outputs/feature_importance.png', dpi=150)
    plt.close()
    
    joblib.dump(clf, 'models/lgbm_baseline.pkl')
    print("Model saved to 'models/lgbm_baseline.pkl'.")
    print("Feature importance plot saved to 'outputs/feature_importance.png'.")

if __name__ == '__main__':
    raw_df = load_data()
    featured_df = preprocess_and_feature_engineering(raw_df)
    build_model(featured_df)
    print("Step 2 and Step 3 Complete!")
