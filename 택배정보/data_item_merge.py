import pandas as pd
import os

# CSV 파일이 있는 폴더
folder_path = '/home/minjae/인공지능_project_ws/택배정보/data'

# 파일 리스트
file_names = [
    f"DWC_KXLCLS_OD_DAY_SIDO_SEOULGU_{year}{month:02d}.csv"
    for year in range(2018, 2024)
    for month in range(1, 13)
]

# 모든 파일을 헤더 포함해서 읽고 이어붙이기
df_list = []

for file in file_names:
    file_path = os.path.join(folder_path, file)
    try:
        df = pd.read_csv(file_path, encoding='euc-kr')
        df_list.append(df)
    except FileNotFoundError:
        print(f"❌ 파일 없음: {file_path}")
    except Exception as e:
        print(f"⚠️ 에러 발생: {file} - {e}")

# 병합
df_combined = pd.concat(df_list, ignore_index=True)

# 불필요한 빈 행 제거
df_combined.dropna(subset=['배송년월일', '수하인_구명'], how='any', inplace=True)

# 총 물동량 열 계산
sum_columns = [col for col in df_combined.columns if col.startswith("대분류_착지물동량")]
df_combined["총_물동량"] = df_combined[sum_columns].sum(axis=1)

# 필요한 열만 선택
df_filtered = df_combined[['배송년월일', '수하인_시명', '수하인_구명', '총_물동량']]

# 👉 날짜 + 구명 기준으로 총 물동량 합산
df_grouped = df_filtered.groupby(['배송년월일', '수하인_시명', '수하인_구명'], as_index=False).agg({'총_물동량': 'sum'})

# 저장
output_path = "/home/minjae/인공지능_project_ws/택배정보/서울시_총물동량_2018_2023_집계.csv"
df_grouped.to_csv(output_path, index=False, encoding='utf-8-sig')

print("✅ 날짜+구 기준으로 총 물동량 집계 완료 →", output_path)
