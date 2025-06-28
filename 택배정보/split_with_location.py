import pandas as pd
import os

# 원본 파일 경로
input_path = "/home/minjae/인공지능_project_ws/택배정보/서울시_총물동량_위경도_최종.csv"
df = pd.read_csv(input_path)

# 출력 폴더 경로
output_folder = "/home/minjae/인공지능_project_ws/택배정보/location"
os.makedirs(output_folder, exist_ok=True)

# 구별로 나누어 저장
gu_names = df['수하인_구명'].unique()

for gu in gu_names:
    gu_df = df[df['수하인_구명'] == gu]
    save_path = os.path.join(output_folder, f"{gu}.csv")
    gu_df.to_csv(save_path, index=False, encoding='utf-8-sig')
    print(f"✅ 저장 완료: {save_path}")

print("🎉 모든 구별 파일 분리 및 저장 완료!")
