import pandas as pd
import numpy as np
import calendar

# 1. 월별 데이터 로드
monthly_file = "소비자물가지수(지출목적별)_2018_1_to_2024_1.csv"
df = pd.read_csv(monthly_file, encoding='utf-8', skiprows=1)

# 2. 전처리
df_monthly = df[['시점', '소계']].copy()
df_monthly['소계'] = pd.to_numeric(df_monthly['소계'], errors='coerce')
df_monthly['date'] = pd.to_datetime(df_monthly['시점'], format='%Y. %m')
df_monthly = df_monthly.sort_values('date').reset_index(drop=True)

# 3. 스무스하게 이어지도록 수정된 일별 생성 로직
daily_dates = []
daily_values = []

previous_end_value = None

for i in range(len(df_monthly) - 1):
    current_date = df_monthly.loc[i, 'date']
    if current_date.year > 2023:
        break

    current_mean = df_monthly.loc[i, '소계']
    next_mean = df_monthly.loc[i + 1, '소계']
    days_in_month = calendar.monthrange(current_date.year, current_date.month)[1]

    delta = next_mean - current_mean
    daily_increment = delta / days_in_month
    noise = np.random.randn(days_in_month)

    if previous_end_value is None:
        start_value = current_mean
    else:
        start_value = previous_end_value  # 이어서 시작

    trend = np.arange(days_in_month) * daily_increment
    values = start_value + trend + noise * daily_increment

    # 평균 조정 (월평균 맞춤)
    adjustment = current_mean - np.mean(values)
    values += adjustment
    values = np.round(values, 2)

    # 마지막 값 저장 → 다음 달 시작점으로 사용
    previous_end_value = values[-1]

    for d in range(days_in_month):
        date = current_date + pd.Timedelta(days=d)
        daily_dates.append(date)
        daily_values.append(values[d])

# 4. 결과 저장
df_daily = pd.DataFrame({'date': daily_dates, 'value': daily_values})
output_path = "2018_1_to_2024_1_delta.csv"
df_daily.to_csv(output_path, index=False)

output_path

