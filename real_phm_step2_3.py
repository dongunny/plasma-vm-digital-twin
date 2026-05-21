import pandas as pd
import numpy as np
import os
import glob
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import lightgbm as lgb
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

def process_real_data(raw_data_path='data/real_raw'):
    print("[Step 2] 진짜 데이터 전처리(Preprocessing) 시작...")
    
    # 센서 데이터가 포함된 test 파일 로드
    csv_files = glob.glob(os.path.join(raw_data_path, '*_test*.csv'))[:1]
    
    dfs = []
    for file in csv_files:
        print(f"  - 로딩 중: {os.path.basename(file)}")
        df = pd.read_csv(file, skiprows=lambda i: i > 0 and i % 10 != 0)
        dfs.append(df)
        
    df = pd.concat(dfs, ignore_index=True)
    print(f"  - 다운샘플링 후 데이터 크기: {len(df):,} 행")
    
    # RUL (잔존 수명) 인공 라벨 생성 (데이터의 끝으로 갈수록 고장이 난다고 가정)
    target_col = 'Synthetic_RUL'
    df[target_col] = len(df) - df.index
    
    # 불필요한 범주형 데이터 드롭
    drop_cols = ['Tool', 'stage', 'Lot', 'runnum', 'recipe', 'time']
    df_clean = df.drop(columns=[c for c in drop_cols if c in df.columns])
    
    # 모든 센서 컬럼을 강제로 숫자형(Numeric)으로 변환
    for col in df_clean.columns:
        df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
        
    df_clean = df_clean.fillna(0)
    
    # 피처 엔지니어링: 이동 평균 추출
    print("  - Feature Engineering (이동 평균 추출) 중...")
    sensor_cols = [c for c in df_clean.columns if c not in [target_col, 'recipe_step']]
    
    for col in sensor_cols:
        df_clean[f'{col}_roll5'] = df_clean[col].rolling(window=5, min_periods=1).mean()
        
    df_clean = df_clean.fillna(0)
    
    print(f"[Step 2] 전처리 완료! 최종 Feature 개수: {len(df_clean.columns) - 1}개")
    return df_clean, target_col

def train_rul_model(df, target_col):
    print("\n[Step 3] 진짜 데이터 기반 RUL(잔존 수명) 예측 모델 학습 시작...")
    
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print(f"  - 학습 데이터: {len(X_train):,} 건 | 테스트 데이터: {len(X_test):,} 건")
    
    model = lgb.LGBMRegressor(n_estimators=100, learning_rate=0.05, max_depth=6, random_state=42)
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], eval_metric='rmse', callbacks=[lgb.early_stopping(20)])
    
    preds = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    
    print(f"\n[Step 3] 예측 성능 평가")
    print(f"  - RMSE: {rmse:.2f} (잔존 수명 오차)")
    print(f"  - MAE: {mae:.2f}")
    print(f"  - R2 Score: {r2:.4f}")
    
    importance = model.feature_importances_
    imp_df = pd.DataFrame({'Feature': X.columns, 'Importance': importance}).sort_values(by='Importance', ascending=False)
    
    os.makedirs('outputs/real', exist_ok=True)
    plt.figure(figsize=(12, 8))
    sns.barplot(x='Importance', y='Feature', data=imp_df.head(15), palette='magma')
    plt.title('Top 15 Critical Sensors for Machine Failure Prediction')
    plt.tight_layout()
    plt.savefig('outputs/real/real_feature_importance.png', dpi=150)
    plt.close()
    
    os.makedirs('models/real', exist_ok=True)
    joblib.dump(model, 'models/real/lgbm_rul_model.pkl')
    
    print("[Step 3] 진짜 모델 및 Feature Importance 그래프 저장 완료!")

if __name__ == '__main__':
    df_processed, target = process_real_data()
    train_rul_model(df_processed, target)
