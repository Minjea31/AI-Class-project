import pandas as pd
import matplotlib.pyplot as plt

# 1. 원본 월별 데이터 로드
monthly_file = "data/소비자물가지수(지출목적별)_2018_1_to_2023_12.csv"
df_monthly = pd.read_csv(monthly_file, encoding='utf-8', skiprows=1)
df_monthly['소계'] = pd.to_numeric(df_monthly['소계'], errors='coerce')
df_monthly['date'] = pd.to_datetime(df_monthly['시점'], format='%Y. %m')

# 2. 생성된 일별 데이터 로드
daily_file = "smooth_gaussian_daily_normalized.csv"
df_daily = pd.read_csv(daily_file)
df_daily['date'] = pd.to_datetime(df_daily['date'])

# 3. 그래프 그리기
plt.figure(figsize=(30, 22))

# 생성된 일별 데이터 (얇은 선)
plt.scatter(df_daily['date'], df_daily['value'], label='Generated Daily', color='steelblue', s=10, zorder=1)

# 원본 월별 데이터 (두꺼운 점 )
plt.scatter(df_monthly['date'], df_monthly['소계'], label='Original Monthly', color='red', s=40, zorder=3)

plt.title("Original Monthly CPI vs Generated Daily CPI")
plt.xlabel("Date")
plt.ylabel("CPI")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("test.pdf", format='pdf', bbox_inches='tight')
plt.show()
