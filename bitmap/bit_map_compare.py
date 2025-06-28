import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from sklearn.preprocessing import StandardScaler
import numpy as np

# 한글 폰트 설정
font_path = '/usr/share/fonts/truetype/nanum/NanumGothic.ttf'  # 폰트 경로 확인
font_prop = fm.FontProperties(fname=font_path)

# Matplotlib에서 한글 폰트와 마이너스 부호 처리 설정
plt.rcParams['font.family'] = font_prop.get_name()
plt.rcParams['axes.unicode_minus'] = False

# CSV 파일 로드
file_path = '/home/minjae/인공지능_project_ws/train/총 데이터_y축 지역명_수정1.csv'
data = pd.read_csv(file_path, encoding='euc-kr')

# 필요한 변수만 선택 (위도, 경도, 구 명 제외)
data_filtered = data[['날짜', '공휴일', '평균기온', '일강수량(mm)', '최대 풍속(m/s)', '일 최심신적설(cm)', '물가지수', '물동량']]

# 같은 날짜에 대해 그룹화하여 물동량 합계 및 평균 계산
data_grouped = data_filtered.groupby('날짜').agg({
    '공휴일': 'mean',          # 공휴일 평균
    '평균기온': 'mean',        # 평균 기온 평균
    '일강수량(mm)': 'mean',   # 일강수량 평균
    '최대 풍속(m/s)': 'mean', # 최대 풍속 평균
    '일 최심신적설(cm)': 'mean', # 일 최심신적설 평균
    '물가지수': 'mean',        # 물가지수 평균
    '물동량': 'sum'            # 물동량 합계
}).reset_index()

# 수치형 데이터만 선택 (문자열 컬럼 제외)
numeric_data = data_grouped.select_dtypes(include=['float64', 'int64'])

# 표준화 (Standardization)
scaler = StandardScaler()
numeric_data_scaled = scaler.fit_transform(numeric_data)

# 표준화된 데이터의 평균과 표준편차 확인
print("표준화된 데이터의 평균: ", np.mean(numeric_data_scaled, axis=0))
print("표준화된 데이터의 표준편차: ", np.std(numeric_data_scaled, axis=0))

# 표준화된 데이터로 상관관계 계산
correlation_matrix = pd.DataFrame(numeric_data_scaled, columns=numeric_data.columns).corr()

# 비트맵으로 상관관계 시각화
plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, cmap='RdYlBu_r', vmin=-1, vmax=1)

# x축 레이블을 위로 올리기 (회전)
plt.xticks(rotation=90)

# y축 레이블을 옆으로 배치 (회전)
plt.yticks(rotation=0)

# 제목 추가 (한글 폰트 적용)
plt.title('상관관계 분석', fontproperties=font_prop, fontsize=20)

# 결과 표시
plt.show()
