import pandas as pd
import numpy as np
import os
import glob
import matplotlib.pyplot as plt
import plotly.express as px

def setup_real_data_pipeline(raw_data_path='data/real_raw', output_path='eda_outputs/real'):
    """
    실제 PHM 2018 원본 데이터셋(CSV)을 로드하고 완벽한 Step 1(EDA 및 스키마 검증)을 수행하는 파이프라인.
    """
    os.makedirs(raw_data_path, exist_ok=True)
    os.makedirs(output_path, exist_ok=True)
    
    csv_files = glob.glob(os.path.join(raw_data_path, '*.csv'))
    
    if not csv_files:
        print(f"[FAIL] 원본 데이터가 '{raw_data_path}'에 없습니다.")
        print("[ACTION REQUIRED] PHM Society에서 원본 '.csv' 파일들을 다운로드하여 위 폴더에 넣어주세요.")
        return False
        
    print(f"[SUCCESS] {len(csv_files)}개의 원본 CSV 파일을 발견했습니다. 로딩을 시작합니다...")
    
    dfs = []
    for file in csv_files:
        try:
            # 원본 데이터 로드 (대용량 데이터이므로 chunking 또는 단순 로드 적용)
            df = pd.read_csv(file)
            df['Source_File'] = os.path.basename(file)
            
            # 파일 이름에서 고장(Fault) 여부 추출 (ex: 01_M01_DC_train_fault_01.csv)
            if 'fault' in file.lower():
                df['Label'] = 1
            else:
                df['Label'] = 0
                
            dfs.append(df)
        except Exception as e:
            print(f"[WARNING] {file} 읽기 실패: {e}")
            
    if not dfs:
        return False
        
    full_df = pd.concat(dfs, ignore_index=True)
    print("\n==================================")
    print("[Step 1] 원본 데이터 스키마 확인")
    print("==================================")
    print(f"- 전체 데이터 행(Rows): {len(full_df):,}")
    print(f"- 수집된 센서 종류(Columns): {len(full_df.columns)}")
    print(f"- 컬럼 목록: {list(full_df.columns)[:5]} ...")
    
    print("\n[Step 1] 결측치(Missing Values) 스캐닝...")
    missing = full_df.isnull().sum()
    print(missing[missing > 0])
    
    # ----------------------------------------
    # 원본 데이터 시계열 시각화 (EDA)
    # ----------------------------------------
    print("\n[Step 1] 원본 데이터 EDA 그래프 추출 중...")
    
    # 랜덤한 결함 파일 하나를 선택하여 시계열 플롯
    fault_files = full_df[full_df['Label'] == 1]['Source_File'].unique()
    if len(fault_files) > 0:
        sample_fault = full_df[full_df['Source_File'] == fault_files[0]]
        
        # 첫 번째 숫자형 컬럼을 Y축으로 시각화 (Time 컬럼이 있으면 X축으로 설정)
        num_cols = sample_fault.select_dtypes(include=[np.number]).columns
        y_col = num_cols[1] if len(num_cols) > 1 else num_cols[0]
        x_col = 'time' if 'time' in [c.lower() for c in num_cols] else sample_fault.index
        
        plt.figure(figsize=(15, 5))
        plt.plot(x_col if isinstance(x_col, pd.Index) else sample_fault[x_col], sample_fault[y_col], color='red')
        plt.title(f'Real Data Time-Series: {fault_files[0]} ({y_col})')
        plt.xlabel('Time Step')
        plt.ylabel('Sensor Value')
        plt.grid(True)
        plt.savefig(os.path.join(output_path, 'real_data_fault_sample.png'), dpi=150)
        plt.close()
        print(f"[SUCCESS] 원본 데이터 EDA 그래프 저장 완료: {output_path}/real_data_fault_sample.png")
    
    print("\n[완벽 완료] 실제 원본 데이터에 대한 Step 1 (로드 및 EDA) 파이프라인 테스트가 끝났습니다.")
    return True

if __name__ == '__main__':
    setup_real_data_pipeline()
