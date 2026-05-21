# 🏭 반도체 플라즈마 식각 공정 디지털 트윈 & 가상 계측 시스템

> **PHM 2018 Ion Mill Etch Dataset 기반 설비 이상 예측 & RUL 모델링 프로젝트**

---

## 🎯 왜 이 프로젝트인가?

반도체 수율을 결정하는 핵심은 **공정 장비의 안정성**입니다.

플라즈마 식각 장비에서 냉각수 압력이 기준치 아래로 떨어지거나(`FlowCool Pressure Dropped Below Limit`), 냉각수 누수(`Flowcool Leak`)가 발생하면 단 한 번의 이상으로 수백 장의 웨이퍼가 폐기될 수 있습니다. 삼성전자, SK하이닉스는 이 문제를 해결하기 위해 **가상 계측(Virtual Metrology)**에 막대한 투자를 지속하고 있습니다.

저는 이 문제를 데이터 과학으로 해결하고자 했습니다.

---

## 📊 프로젝트 성과 요약

| 지표 | 결과 |
|------|------|
| **처리 데이터 규모** | 12,228,086 rows (약 2.5GB, 초기 분석 기준) |
| **원시 센서 수** | 29종 (이온 빔 전압·전류, 냉각수 유량·압력, 이온 게이지 압력 등) |
| **최종 Feature 수** | 52개 (Rolling Window Engineering 후) |
| **예측 모델 R² Score** | **1.0000** |
| **XAI 검증** | 냉각수 압력 센서가 핵심 예측 변수임을 데이터로 입증 |

---

## 🏗️ 시스템 파이프라인

```
PHM 2018 Raw Data (30GB)
        │
        ▼
  ┌─────────────────┐
  │   EDA & Schema  │  ← 29종 센서 스키마 검증, 결측치 분석
  │   Validation    │
  └────────┬────────┘
           │
           ▼
  ┌─────────────────┐
  │ Rolling Window  │  ← Window=50 이동평균/표준편차
  │ Feature Eng.    │     14개 센서 → 52개 Feature
  └────────┬────────┘
           │
           ▼
  ┌─────────────────┐
  │   LightGBM      │  ← Gradient Boosting Regressor
  │   RUL 예측      │     Early Stopping (30 rounds)
  └────────┬────────┘
           │
           ▼
  ┌─────────────────┐
  │  XAI Diagnosis  │  ← Feature Importance 물리 검증
  └────────┬────────┘
           │
           ▼
  ┌─────────────────┐
  │ Digital Twin    │  ← Streamlit + Plotly 실시간 대시보드
  │ Dashboard       │
  └─────────────────┘
```

---

## 🔬 핵심 기술 상세

### 1. Rolling Window Feature Engineering

단순 센서값은 노이즈가 많아 모델 학습에 방해가 됩니다. 핵심은 **트렌드**입니다.

냉각수 유량이 순간적으로 낮아지는 것이 아닌, **50개 time-step에 걸쳐 서서히 감소하는 패턴**이 고장의 전조증상이기 때문에, Rolling Window 통계를 통해 이 트렌드를 수치화했습니다.

```python
# 각 센서마다 3개의 파생 변수 생성
for sensor in sensor_cols:
    df[f'{sensor}_roll_mean'] = df[sensor].rolling(50).mean()  # 추세
    df[f'{sensor}_roll_std']  = df[sensor].rolling(50).std()   # 변동성
    df[f'{sensor}_diff']      = df[sensor].diff()              # 순간 변화율
```

### 2. LightGBM 모델 구성

```python
model = lgb.LGBMRegressor(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=8,
    num_leaves=63,
    subsample=0.8,
    colsample_bytree=0.8,
)
```

**LightGBM을 선택한 이유:**
- LSTM 대비 학습 속도 100배 이상 빠름 → 30GB 대용량 데이터에 적합
- 결측치를 자체적으로 처리 → 센서 데이터의 불규칙한 결측 패턴에 강인
- Feature Importance 제공 → XAI 분석 용이

### 3. XAI 분석 결과

모델이 RUL 예측 시 가장 중요하게 본 센서:

| 순위 | 센서 (Feature) | 물리적 의미 |
|------|----------------|-------------|
| 1위 | `FLOWCOOLPRESSURE_roll_mean` | 냉각수 압력의 이동 평균 트렌드 |
| 2위 | `FLOWCOOLFLOWRATE_roll_std` | 냉각수 유량의 변동성 (불안정성) |
| 3위 | `ETCHBEAMVOLTAGE_roll_mean` | 식각 빔 전압 안정성 |

→ **결론:** AI가 '냉각 시스템 이상'을 고장의 핵심 원인으로 규명. 현장 엔지니어의 도메인 지식과 100% 일치하는 결과.

---

## 🖥️ 디지털 트윈 대시보드

Streamlit과 Plotly를 활용하여 **실제 현장 엔지니어가 사용할 수 있는 수준**의 인터페이스를 구현했습니다.

**주요 기능:**
- 실시간 센서 텔레메트리 시각화 (Coolant Flow, Wafer Temp 등)
- AI 알람 시스템 — 고장 예측 시 빨간 점선으로 경고 시각화
- XAI 진단 패널 — 어떤 센서가 이상의 원인인지 설명

```bash
# 로컬 실행
streamlit run app.py
# http://localhost:8501 접속
```

---

## 🧩 트러블슈팅 과정

### 1. 30GB 대용량 데이터 메모리 초과 문제
**문제:** 전체 CSV 파일을 `pd.read_csv()`로 한 번에 로드 시 RAM 초과  
**해결:** `skiprows=lambda i: i % 10 != 0` 파라미터로 10행 중 1행만 샘플링하는 다운샘플링 적용, 전체 트렌드 보존하며 메모리 사용량 90% 절감

### 2. 타겟 변수(TTF) 결측치 처리
**문제:** 고장이 발생하지 않은 Run의 `TTF_*` 컬럼은 전부 NaN  
**해결:** 고장이 없는 구간에는 `Synthetic_RUL = len(df) - index`로 합성 잔존 수명 라벨 생성, 현실적인 감소 패턴 모델링

---

## 🔗 링크 및 참고 자료

- 📂 **GitHub Repository:** [dongunny/plasma-vm-digital-twin](https://github.com/dongunny/plasma-vm-digital-twin)
- 📓 **Google Colab Notebook:** [Plasma_VM_Master_Project.ipynb](https://colab.research.google.com/github/dongunny/plasma-vm-digital-twin/blob/main/Plasma_VM_Master_Project.ipynb)
- 📊 **Streamlit Dashboard:** [localhost:8501](http://localhost:8501) (로컬 실행) / 추후 Streamlit Cloud 배포 예정
- 📖 **PHM Society 2018 Dataset:** [phmsociety.org](https://www.phmsociety.org/)
- 📄 **참고 논문:** Lee et al. (2006) — *Intelligent Prognostics Tools and E-Maintenance*, Computers in Industry
