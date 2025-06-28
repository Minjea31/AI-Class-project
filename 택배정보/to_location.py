import pandas as pd
import requests
import json
import time

# 파일 경로
file_path = "/home/minjae/인공지능_project_ws/택배정보/서울시_총물동량_2018_2023_집계.csv"
df = pd.read_csv(file_path)

# 카카오 REST API 키 (주의: KakaoAK + 공백 포함)
rest_api_key = "KakaoAK ac1021e5158752b266d101001cb1eea0"

# 주소 → 위도/경도 변환 함수
def lat_long(address):
    url = "https://dapi.kakao.com/v2/local/search/address.json?query=" + address
    headers = {"Authorization": rest_api_key}

    try:
        response = requests.get(url, headers=headers)
        json_result = response.json()
        if 'documents' in json_result and len(json_result['documents']) > 0:
            address_xy = json_result['documents'][0]['address']
            return float(address_xy['x']), float(address_xy['y'])  # 경도, 위도
        else:
            return None, None
    except Exception as e:
        print(f"에러 발생({address}):", e)
        return None, None

# 구 이름별 위경도 캐시
coord_cache = {}
longitudes = []
latitudes = []

for gu in df['수하인_구명']:
    full_addr = "서울특별시 " + str(gu)

    if full_addr in coord_cache:
        lon, lat = coord_cache[full_addr]
    else:
        lon, lat = lat_long(full_addr)
        coord_cache[full_addr] = (lon, lat)
        time.sleep(0.2)

    longitudes.append(lon)
    latitudes.append(lat)

# 위경도 컬럼 추가
df['경도'] = longitudes
df['위도'] = latitudes

# 결과 저장
output_path = "/home/minjae/인공지능_project_ws/택배정보/서울시_총물동량_위경도_최종.csv"
df.to_csv(output_path, index=False, encoding='utf-8-sig')

print(f"✅ 완료: 위도/경도 포함된 최종 CSV 저장됨 → {output_path}")