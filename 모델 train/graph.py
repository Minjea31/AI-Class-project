import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import pandas as pd
import numpy as np

# 한글 폰트 설정
font_path = '/usr/share/fonts/truetype/nanum/NanumGothic.ttf'
font_prop = fm.FontProperties(fname=font_path)

plt.rcParams['font.family'] = font_prop.get_name()
plt.rcParams['axes.unicode_minus'] = False

# shp 파일 읽기
shp_path = '/home/minjae/인공지능_project_ws/seoul_Map/LARD_ADM_SECT_SGG_서울/LARD_ADM_SECT_SGG_11_202505.shp'
gdf = gpd.read_file(shp_path, encoding='euc-kr')

# CSV 데이터 읽기 (업로드된 경로에 맞게)
csv_path = '/home/minjae/인공지능_project_ws/택배정보/서울시_총물동량_2018_2023_집계.csv'
df = pd.read_csv(csv_path, encoding='utf-8')

# 원하는 날짜 데이터 필터링 (예: 2020년 12월 31일)
target_date = 20201231
df_date = df[df['배송년월일'] == target_date]

# 구별 물동량 합계 (수하인_구명 기준)
df_sum = df_date.groupby('수하인_구명')['총_물동량'].sum().reset_index()

# shp의 구 이름과 매칭 위해 "서울특별시 " 제거
gdf['구명'] = gdf['SGG_NM'].str.replace("서울특별시 ", "")

# shp에 물동량 데이터 병합 (left join)
gdf = gdf.merge(df_sum, how='left', left_on='구명', right_on='수하인_구명')

# NaN은 0으로 처리
gdf['총_물동량'] = gdf['총_물동량'].fillna(0)

# 물동량에 따른 색상 매핑 - 연한 초록~진한 초록
vmin = gdf['총_물동량'].min()
vmax = gdf['총_물동량'].max()

cmap = plt.cm.Greens
gdf['color'] = gdf['총_물동량'].apply(lambda x: cmap((x - vmin) / (vmax - vmin)) if vmax > vmin else cmap(0))

# 지도 그리기
fig, ax = plt.subplots(figsize=(30, 30))
gdf.plot(ax=ax, color=gdf['color'], edgecolor='black')

# 구 이름과 물동량 같이 표시
for idx, row in gdf.iterrows():
    centroid = row.geometry.centroid
    text_str = f"{row['구명']}\n{int(row['총_물동량']):,}"
    ax.text(centroid.x, centroid.y, text_str, fontproperties=font_prop,
            fontsize=15, ha='center', fontweight='bold')

plt.title(f"서울시 {str(target_date)[:4]}년 {str(target_date)[4:6]}월 {str(target_date)[6:]}일 구별 택배 물량 분포",
          fontproperties=font_prop, fontsize=20)
plt.axis('off')
plt.show()