import pandas as pd
from sklearn.preprocessing import StandardScaler


df = pd.read_csv('weather.csv', encoding='utf-8-sig')

# 필요 없는 열 제거
df = df.drop(columns=['지점', '지점명'])

# 표준화
numeric_cols = ['최저기온(°C)', '최고기온(°C)', '일강수량(mm)', '최대 풍속(m/s)', '일 최심신적설(cm)']
scaler = StandardScaler()
df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

# 비어 있는 값 0으로 채우기
df.fillna(0, inplace=True)

# 저장
df.to_csv('weather.csv', index=False, encoding='utf-8-sig', float_format='%.4f')
