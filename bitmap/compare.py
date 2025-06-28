import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from sklearn.preprocessing import StandardScaler

# 한글 폰트 설정
font_path = '/usr/share/fonts/truetype/nanum/NanumGothic.ttf'  # 폰트 경로 확인
font_prop = fm.FontProperties(fname=font_path)

# Matplotlib에서 한글 폰트와 마이너스 부호 처리 설정
plt.rcParams['font.family'] = font_prop.get_name()
plt.rcParams['axes.unicode_minus'] = False

# 첫 번째 파일 (총지수 데이터) 로드
index_data_path = '/home/minjae/인공지능_project_ws/총지수/best/final_summary.csv'
index_data = pd.read_csv(index_data_path, encoding='utf-8', encoding_errors='ignore')

# 두 번째 파일 (택배 정보 데이터) 로드
delivery_data_path = '/home/minjae/인공지능_project_ws/택배정보/서울시_총물동량_2018_2023_집계.csv'
delivery_data = pd.read_csv(delivery_data_path, encoding='utf-8', encoding_errors='ignore')

# 1. 날짜별로 집계하기
# 첫 번째 데이터에서 날짜별로 평균을 구해야 할 컬럼만 선택
index_data['날짜'] = pd.to_datetime(index_data['date']).dt.strftime('%Y-%m-%d')  # 날짜 형식 통일
index_grouped = index_data.groupby('날짜').agg({
    'value': 'mean',  # 총지수 평균
}).reset_index()

# 두 번째 데이터에서 날짜별로 물동량 합계 구하기
delivery_data['날짜'] = pd.to_datetime(delivery_data['배송년월일'], format='%Y%m%d').dt.strftime('%Y-%m-%d')
delivery_grouped = delivery_data.groupby('날짜')['총_물동량'].sum().reset_index()

# 2. 데이터 병합: 날짜를 기준으로 합치기
merged_data = pd.merge(index_grouped, delivery_grouped, on='날짜', how='inner')

# 날짜 형식 일관성 확인 및 변경
merged_data['날짜'] = pd.to_datetime(merged_data['날짜'], errors='coerce')
merged_data = merged_data.dropna(subset=['날짜'])  # 잘못된 날짜 데이터 삭제

# 3. NaN 값 처리 및 숫자형 변환
merged_data['value'] = pd.to_numeric(merged_data['value'], errors='coerce')  # 숫자형으로 변환
merged_data['총_물동량'] = pd.to_numeric(merged_data['총_물동량'], errors='coerce')  # 숫자형으로 변환

# NaN 값 처리: NaN을 0으로 대체 (또는 평균값 등으로 대체 가능)
merged_data = merged_data.fillna(0)

# 4. 표준화 (Standardization)
scaler = StandardScaler()
# 'value'와 '총_물동량' 모두 표준화
scaled_data = scaler.fit_transform(merged_data[['value', '총_물동량']])

# 표준화된 데이터를 데이터프레임으로 변환
scaled_df = pd.DataFrame(scaled_data, columns=['value', '총_물동량'])

# 5. 날짜별로 물동량, 총지수 시계열 그래프
plt.figure(figsize=(10, 6))
plt.plot(merged_data['날짜'], scaled_df['value'], label='표준화된 총지수 (value)', color='blue')
plt.plot(merged_data['날짜'], scaled_df['총_물동량'], label='표준화된 물동량', color='red')
plt.xlabel('날짜')
plt.ylabel('표준화된 값')
plt.title('날짜별 물동량 및 총지수 시계열', fontproperties=font_prop, fontsize=16)
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# 6. 상관관계 계산 (표준화된 데이터 사용)
correlation_matrix = scaled_df.corr()

# 상관관계 시각화
plt.figure(figsize=(8, 6))
sns.heatmap(correlation_matrix, annot=True, cmap='RdYlBu_r', vmin=0, vmax=1)

# 제목 추가 (한글 폰트 적용)
plt.title('상관관계 분석 (0~1)', fontproperties=font_prop, fontsize=20)

# 결과 표시
plt.show()

# 산점도 시각화 (상관관계가 없으면 산점도로 직접 확인)
plt.figure(figsize=(8, 6))
sns.scatterplot(x='value', y='총_물동량', data=scaled_df)
plt.title('산점도: value vs 총_물동량', fontproperties=font_prop, fontsize=20)
plt.show()

# 병합된 데이터 CSV로 저장
output_path = '/home/minjae/인공지능_project_ws/merged_data.csv'
merged_data.to_csv(output_path, index=False, encoding='utf-8')
print(f"병합된 데이터가 {output_path}에 저장되었습니다.")
