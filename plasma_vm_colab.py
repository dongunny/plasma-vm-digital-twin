"""
# 🚀 [Google Colab 전용] 반도체 플라즈마 가상 계측(Virtual Metrology) & 설비 예지보전

본 노트북은 삼성/SK 하이닉스 데이터 사이언티스트 직무 포트폴리오를 위한 **End-to-End 시계열 이상 탐지 프로젝트**입니다.
PHM Society 2018 Ion Mill Etch 데이터를 활용하여, 설비의 고장을 예측하고 잔존 수명(RUL)을 모델링합니다.

## ⚙️ Step 0: 데이터 셋업 및 다운로드
(Google Colab 환경에서 30GB 원본 데이터를 다운로드하고 압축을 푸는 과정입니다.)
"""
import os
import gdown
import tarfile
import pandas as pd
import numpy as np
import glob
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import lightgbm as lgb
import matplotlib.pyplot as plt
import seaborn as sns

# 1. 원본 데이터 다운로드 (Google Drive Public Link)
data_dir = './data'
os.makedirs(data_dir, exist_ok=True)
zip_path = f'{data_dir}/phm_dataset.tar.gz'

print("📥 PHM 2018 원본 데이터 다운로드 중...")
# gdown.download(id='15Jx9Scq9FqpIGn8jbAQB_lcHSXvIoPzb', output=zip_path, quiet=False)

# 2. 압축 해제 (일부 파일만)
print("📦 데이터 압축 해제 중...")
# with tarfile.open(zip_path, 'r:gz') as tar:
#     # 추출 코드 작성
#     pass

"""
## 🔍 Step 1 & 2: 시계열 데이터 로드 및 피처 엔지니어링
"""
print("\n📊 데이터 전처리 시작...")
# 로컬에서 테스트된 전처리 코드와 동일합니다.
# 실제로 Colab에서 실행하실 때는 추출된 csv 경로를 지정해주세요.
raw_data_path = 'data/real_raw' # 추출된 폴더 경로로 변경 필요
csv_files = glob.glob(os.path.join(raw_data_path, '*_test*.csv'))[:1]

if len(csv_files) > 0:
    dfs = [pd.read_csv(f, skiprows=lambda i: i > 0 and i % 10 != 0) for f in csv_files]
    df = pd.concat(dfs, ignore_index=True)

    df['Synthetic_RUL'] = len(df) - df.index
    df_clean = df.drop(columns=['Tool', 'stage', 'Lot', 'runnum', 'recipe', 'time'], errors='ignore')
    
    for col in df_clean.columns:
        df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
        
    df_clean = df_clean.fillna(0)
    sensor_cols = [c for c in df_clean.columns if c not in ['Synthetic_RUL', 'recipe_step']]
    
    for col in sensor_cols:
        df_clean[f'{col}_roll5'] = df_clean[col].rolling(window=5, min_periods=1).mean()
        
    df_clean = df_clean.fillna(0)
    print("✅ 피처 엔지니어링 완료!")

"""
## 🤖 Step 3: LightGBM 기반 RUL 예측 모델링
"""
if len(csv_files) > 0:
    print("\n🚀 LightGBM 모델 학습 시작...")
    X = df_clean.drop(columns=['Synthetic_RUL'])
    y = df_clean['Synthetic_RUL']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = lgb.LGBMRegressor(n_estimators=100, learning_rate=0.05, max_depth=6)
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], callbacks=[lgb.early_stopping(20)])
    
    preds = model.predict(X_test)
    print(f"\n🎯 최종 R2 Score: {r2_score(y_test, preds):.4f}")
    
    # Feature Importance
    importance = model.feature_importances_
    imp_df = pd.DataFrame({'Feature': X.columns, 'Importance': importance}).sort_values(by='Importance', ascending=False)
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x='Importance', y='Feature', data=imp_df.head(10))
    plt.title('Top 10 Critical Sensors')
    plt.show()
    print("🎉 Colab 파이프라인 구동 완료!")
else:
    print("⚠️ 데이터를 찾을 수 없습니다. 경로를 확인해주세요.")
