import pandas as pd
import numpy as np
import calendar

# 1. CSV 파일 로드
file_path = "소비자물가지수(지출목적별)_2018_1_to_2023_12.csv"
df = pd.read_csv(file_path, encoding='utf-8', skiprows=1)

# 2. 필요한 열 추출 및 전처리
df_monthly = df[['시점', '소계']].copy()
df_monthly['소계'] = pd.to_numeric(df_monthly['소계'], errors='coerce')
df_monthly['date'] = pd.to_datetime(df_monthly['시점'], format='%Y. %m')
df_monthly = df_monthly[df_monthly['date'].dt.year <= 2023].reset_index(drop=True)

# 3. 스무스 + 정규분포 + 평균 보정 방식으로 일별 데이터 생성
daily_dates = []
daily_values = []


# 3. 변화량(차분) 계산
df_monthly['diff'] = df_monthly['소계'].diff()

# 4. 변화량의 표준편차 계산
std_of_diff = df_monthly['diff'].std()


for i in range(len(df_monthly)):
    mean = df_monthly.loc[i, '소계']
    current_date = df_monthly.loc[i, 'date']
    days = calendar.monthrange(current_date.year, current_date.month)[1]

    # 다음 달 평균 (없으면 현재와 같게 설정)
    if i < len(df_monthly) - 1:
        next_mean = df_monthly.loc[i + 1, '소계']
    else:
        next_mean = mean

    # 1. 선형 트렌드 생성
    trend = np.linspace(mean, next_mean, days)

    # 2. 정규분포 노이즈 생성
    noise_std = std_of_diff
    noise = np.random.randn(days) * noise_std

    # 3. 트렌드 + 노이즈
    values = mean + noise

    # 4. 평균 보정 (월평균과 정확히 맞춤)
    values += (mean - np.mean(values))
    values = np.round(values, 2)

    # 5. 날짜 생성 및 누적
    dates = pd.date_range(start=current_date, periods=days, freq='D')
    daily_dates.extend(dates)
    daily_values.extend(values)

# 4. 결과 저장
df_daily = pd.DataFrame({'date': daily_dates, 'value': daily_values})
output_path = "final summary.csv"
df_daily.to_csv(output_path, index=False)

output_path

