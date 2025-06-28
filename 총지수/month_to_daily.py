import pandas as pd
import numpy as np
import calendar

# 1. CSV 파일 경로 (사용자 환경에 맞게 수정)
file_path = "소비자물가지수(지출목적별)_2018_1_to_2023_12.csv"

# 2. 첫 줄은 컬럼명 정리용이므로 skip
df = pd.read_csv(file_path, encoding='utf-8', skiprows=1)

# 3. '시점'과 '소계' 열 추출
df_monthly = df[['시점', '소계']].copy()

# 4. 소계 열을 실수형으로 변환
df_monthly['소계'] = pd.to_numeric(df_monthly['소계'], errors='coerce')

# 5. '시점'을 datetime으로 변환
df_monthly['date'] = pd.to_datetime(df_monthly['시점'], format='%Y. %m')
df_monthly = df_monthly.sort_values('date').reset_index(drop=True)

# 6. 전체 월별 값의 표준편차 계산
std_value = df_monthly['소계'].std()

# 7. 정규분포 기반 일별 데이터 생성 (각 월의 평균을 유지하도록 정규화)
daily_data = []
daily_dates = []

for _, row in df_monthly.iterrows():
    mean = row['소계']
    month_start = row['date']
    days = calendar.monthrange(month_start.year, month_start.month)[1]

    # 평균 0, 표준편차 1 노이즈 생성
    noise = np.random.randn(days)
    values = mean + noise * std_value

    # 월평균 정규화
    adjustment = mean - np.mean(values)
    values += adjustment

    # 반올림
    values = np.round(values, 2)

    # 날짜 생성
    dates = pd.date_range(start=month_start, periods=days, freq='D')

    # 누적 저장
    daily_data.extend(values)
    daily_dates.extend(dates)

# 8. 일별 데이터프레임 생성 및 저장
df_daily = pd.DataFrame({'date': daily_dates, 'value': daily_data})
df_daily.to_csv("month+noise*std.csv", index=False)

# 확인 메시지 출력
print("✅ Saved to month+noise*std.csv")

