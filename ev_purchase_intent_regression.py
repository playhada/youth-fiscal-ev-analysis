# -*- coding: utf-8 -*-
"""
EV 설문조사 — 구매의향 다중회귀분석 (7.2절)
Colab에서 그대로 실행 가능하도록 작성.

⚠️ 참고: 프로젝트 문서(EV설문_분석결과_요약.md)에는 이 회귀분석의 "결과"만 저장돼 있고
(N=418, R²=0.33, EV호감도 β=0.52 p<0.001, 수도권거주 p=0.025, 나머지 전부 p>0.05),
실제로 돌렸던 원본 코드 파일은 제 메모리/프로젝트 문서에 남아있지 않습니다.
그래서 아래 코드는 그 결과와 동일한 방법론(구매의향을 종속변수로, EV호감도·보조금인지도·
연령·소득·학생여부·차량보유여부·수도권거주여부를 독립변수로 하는 OLS 다중회귀)을
재구성한 것입니다. 변수명(컬럼명)은 실제 구글시트 응답 데이터 헤더에 맞게
아래 COLUMN MAP 부분만 수정하면 됩니다.
"""

# ── 0. 설치 (Colab 최초 1회) ─────────────────────────────
# !pip install statsmodels pandas -q

import pandas as pd
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf

# ── 1. 데이터 불러오기 ─────────────────────────────────────
# 구글시트 응답 결과를 CSV로 내보내서 Colab에 업로드하거나,
# 구글시트 공유 링크(CSV export)로 바로 읽어와도 됩니다.

# 방법 A: 파일 업로드
from google.colab import files
uploaded = files.upload()
filename = list(uploaded.keys())[0]
df = pd.read_csv(filename)

# 방법 B: 구글시트 링크로 바로 읽기 (원하면 이걸로 교체)
# sheet_url = "https://docs.google.com/spreadsheets/d/<SHEET_ID>/export?format=csv&gid=<GID>"
# df = pd.read_csv(sheet_url)

print(df.shape)
df.head()

# ── 2. 컬럼명 매핑 ─────────────────────────────────────────
# 실제 구글폼 응답 시트는 컬럼명이 "Q11" 같은 코드가 아니라 문항 전체 텍스트라
# 텍스트 매칭 대신 df.columns.tolist()로 확인한 "순서(인덱스)"로 매핑합니다.
# (연주가 확인해준 컬럼 순서 기준: 0=타임스탬프, 1=동의여부, 2=면허, 3=차량보유,
#  4=연령대, 5=성별, 6=직업, 7=거주지역, 8=소득, ... 15=EV호감도, 16=보조금인지도,
#  ... 20=현재수준 보조금 시 구매의향)
#
# ⚠️ 혹시 나중에 응답이 더 쌓이거나 시트 구조가 바뀌면, 아래처럼 다시 확인 후
#    인덱스만 조정하면 됩니다:
#    for i, col in enumerate(df.columns): print(i, col)

cols = df.columns.tolist()

COLUMN_MAP = {
    "purchase_intent": cols[20],     # 현재수준 보조금 시 구매의향 (5점) — 종속변수
    "ev_favorability": cols[15],     # EV 호감도 (5점)
    "subsidy_awareness": cols[16],   # 보조금 정책 인지도 (3단계)
    "age_group": cols[4],            # 연령대
    "income": cols[8],               # 가구연소득 (선택응답이라 결측 있을 수 있음)
    "is_student": cols[6],           # 직업 (학생 여부 판별용 — 재학여부 문항 자체가 없어서 대체)
    "owns_vehicle": cols[3],         # 차량 보유 여부
    "region": cols[7],               # 거주지역 (수도권 여부 판별용)
}

df = df.rename(columns={v: k for k, v in COLUMN_MAP.items()})

# ── 3. 변수 가공 ────────────────────────────────────────────
# 실제 응답을 보니 연령대·소득·보조금인지도·EV호감도·구매의향 전부
# "①②③④⑤" 같은 원문자 번호가 응답 맨 앞에 붙는 5점(또는 구간형) 척도로 돼있음.
# → 텍스트 전체를 매칭하는 대신, 맨 앞 원문자 번호만 뽑아서 1~5 숫자로 변환하는
#   공통 함수를 씀. 이렇게 하면 뒤에 붙는 설명 문구가 조금 달라도 안전함.

CIRCLED = {"①": 1, "②": 2, "③": 3, "④": 4, "⑤": 5, "⑥": 6, "⑦": 7}

def circled_to_num(series):
    """'④ 50대' 같은 응답에서 맨 앞 원문자를 뽑아 1~7 숫자로 변환. 매칭 안되면 NaN."""
    return series.astype(str).str.strip().str[0].map(CIRCLED)

# 진단용: 변환 후에도 NaN이 너무 많으면 여기서 값을 확인
for c in ["age_group", "income", "subsidy_awareness"]:
    print(c, "원문자 추출 결과 →", circled_to_num(df[c]).value_counts(dropna=False).to_dict())

# 3-1. 연령대 (①20대 ②30대 ③40대 ④50대 ⑤60대 이상) → 중간값으로 연속형 치환
age_num_map = {1: 25, 2: 35, 3: 45, 4: 55, 5: 65}
df["age"] = circled_to_num(df["age_group"]).map(age_num_map)

# 3-2. 소득 구간 (①3천미만 ②3천~5천 ③5천~8천 ④8천~1억 ⑤1억이상) → 중간값(만원 단위)
income_num_map = {1: 2500, 2: 4000, 3: 6500, 4: 9000, 5: 11000}
df["income_num"] = circled_to_num(df["income"]).map(income_num_map)

# 3-3. 학생 여부 더미 — 직업 문항에 "학생(대학생/대학원생)" 정식 옵션 외에
#   "취준생", "백수", "은태자" 같은 자유서술(기타) 잡음 응답이 섞여 있어서
#   "학생"이라는 문자열이 포함된 경우만 1로 처리 (정식 옵션만 인정, 잡음은 0으로 취급)
df["student_dummy"] = df["is_student"].fillna("").str.contains("학생").astype(int)

# 3-4. 차량 보유 여부 더미 (실제 응답은 "아니오" — "아니요" 아님, 주의)
df["owns_vehicle_dummy"] = np.select(
    [df["owns_vehicle"] == "예", df["owns_vehicle"] == "아니오"],
    [1, 0],
    default=np.nan,
)

# 3-5. 수도권 거주 더미 (서울/경기/인천 → 1, 그 외 → 0)
capital_region = ["서울", "경기", "인천"]
df["capital_dummy"] = df["region"].isin(capital_region).astype(int)

# 3-6. 보조금 인지도 (①전혀모른다 ~ ⑤확실하게안다) → 1~5 연속형
df["subsidy_awareness_num"] = circled_to_num(df["subsidy_awareness"])

# 3-7. EV 호감도, 구매의향도 동일하게 ①~⑤ 원문자 척도이므로 숫자로 변환
#   (이전 버전 코드는 이 변환을 빼먹어서 애초에 문자열 그대로 회귀에 들어갔던 게
#    N=0의 진짜 원인 중 하나 — dropna 이전에 이미 전부 NaN 대상이었음)
df["ev_favorability"] = circled_to_num(df["ev_favorability"])
df["purchase_intent"] = circled_to_num(df["purchase_intent"])

# ── 4. 결측치 제거 (요약 문서 기준 N=418) ────────────────────
model_vars = [
    "purchase_intent", "ev_favorability", "subsidy_awareness_num",
    "age", "income_num", "student_dummy", "owns_vehicle_dummy", "capital_dummy",
]
df_model = df[model_vars].dropna()
print(f"분석 대상 N = {len(df_model)}")

# ── 5. 다중회귀분석 (OLS) ────────────────────────────────────
formula = (
    "purchase_intent ~ ev_favorability + subsidy_awareness_num + age "
    "+ income_num + student_dummy + owns_vehicle_dummy + capital_dummy"
)

model = smf.ols(formula=formula, data=df_model).fit()
print(model.summary())

# ── 6. 표준화 계수(β) 확인 — 보고서에서 β=0.52 등으로 인용한 값 ──
from scipy.stats import zscore

df_z = df_model.copy()
for col in model_vars:
    df_z[col] = zscore(df_z[col], ddof=1)

model_std = smf.ols(formula=formula, data=df_z).fit()
print("\n=== 표준화 회귀계수(β) ===")
print(model_std.params.round(3))
print("\n=== R-squared ===")
print(round(model.rsquared, 3))

# ── 7. VIF (다중공선성 점검, 선택) ───────────────────────────
from statsmodels.stats.outliers_influence import variance_inflation_factor

X = sm.add_constant(df_model[model_vars[1:]])
vif = pd.DataFrame({
    "variable": X.columns,
    "VIF": [variance_inflation_factor(X.values, i) for i in range(X.shape[1])],
})
print("\n=== VIF ===")
print(vif)
