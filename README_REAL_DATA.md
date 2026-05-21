# PHM 2018 Data Challenge (Ion Mill Etch) 원본 데이터 수집 가이드

현재 `Phase5_Plasma_VM` 프로젝트는 초기 개발을 위해 '고정밀 합성 데이터(Synthetic Data)'로 동작하고 있습니다. 
완벽한 포트폴리오를 위해 **실제 대회 원본 데이터(30GB)** 로 교체하려면 아래 절차를 따라주세요.

## 📥 1. 원본 데이터 다운로드 절차
본 데이터셋은 보안 및 용량 문제로 자동화된 다운로드가 불가능하며, 회원가입 후 직접 다운로드해야 합니다.

1. **PHM Society 공식 사이트 접속:** [PHM Data Challenge 2018](https://www.phmsociety.org/) 또는 [NASA DASHlink](https://c3.nasa.gov/dashlink/resources/1066/) 에 접속합니다.
2. **계정 생성 및 로그인:** 무료 회원가입 후 로그인합니다.
3. **데이터 다운로드:** `phm_data_challenge_2018.tar.gz` (또는 ZIP 파일)을 다운로드합니다.
4. **압축 해제:** 다운로드한 파일의 압축을 풀면 여러 개의 `csv` 파일(`01_M01_DC_train_...csv` 등)이 나옵니다.

## 📂 2. 데이터 폴더 배치
압축을 푼 원본 `.csv` 파일들을 모두 아래 경로에 복사하여 붙여넣습니다.

*   **배치 경로:** `g:\내 드라이브\260503 백업\2026 HPC\Phase5_Plasma_VM\data\real_raw`

## 🚀 3. 원본 데이터 파이프라인 (Step 1) 실행
파일 배치가 끝났다면, 원본 데이터를 자동으로 로드하고 분석(EDA)하는 코드를 실행합니다.

```bash
cd "g:\내 드라이브\260503 백업\2026 HPC\Phase5_Plasma_VM"
python real_phm_step1.py
```

이 스크립트가 성공적으로 실행되면, `eda_outputs/real` 폴더에 실제 장비 센서 데이터의 분포와 결함 발생 차트가 저장됩니다. 
이후 Step 2(전처리)와 Step 3(모델링)도 이 `real_raw` 데이터를 바라보도록 경로만 수정하면 완벽하게 실제 데이터 프로젝트로 전환됩니다!
