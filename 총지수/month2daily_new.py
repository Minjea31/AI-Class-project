import pandas as pd
import numpy as np
import calendar

# 1. CSV 파일 로드
file_path = "소비자물가지수(지출목적별)_2018_1_to_2024_1.csv"
df = pd.read_csv(file_path, encoding='utf-8', skiprows=1)

# 2. '시점'과 '소계' 열 추출 및 전처리
df_monthly = df[['시점', '소계']].copy()
df_monthly['소계'] = pd.to_numeric(df_monthly['소계'], errors='coerce')
df_monthly['date'] = pd.to_datetime(df_monthly['시점'], format='%Y. %m')
df_monthly = df_monthly[df_monthly['date'].dt.year <= 2023].reset_index(drop=True)

# 전체 월별 값의 표준편차 계산
std_value = df_monthly['소계'].std()

# 3. 일별 데이터 생성: 모든 월에 대해 standardization 후 평균 복원
daily_dates = []
daily_values = []

for i in range(len(df_monthly)):
    mean = df_monthly.loc[i, '소계']
    current_date = df_monthly.loc[i, 'date']
    days = calendar.monthrange(current_date.year, current_date.month)[1]

    # 랜덤 노이즈 생성 + 표준편차 스케일링
    raw = mean + np.random.randn(days) * std_value

    # 1) 표준화
    z = (raw - np.mean(raw)) / np.std(raw)

    # 2) 스케일 축소 (이상치 줄이기)
    z_scaled = z * 0.5  # 표준편차를 절반으로 줄임

    # 3) 다시 월 평균으로 되돌림
    values = z_scaled * np.std(raw) + mean
    values = np.round(values, 2)

    # 날짜 생성
    dates = pd.date_range(start=current_date, periods=days, freq='D')

    daily_dates.extend(dates)
    daily_values.extend(values)

# 4. 결과 저장
df_daily = pd.DataFrame({'date': daily_dates, 'value': daily_values})
output_path = "month_to_daily_standardized_all_months.csv"
df_daily.to_csv(output_path, index=False)

output_path

