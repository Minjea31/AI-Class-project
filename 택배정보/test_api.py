# 필요한 라이브러리 설치 (한 번만 하면 됨)
# !pip install requests

import requests
import json

# 카카오 REST API 키 입력 (KakaoAK 뒤에 한 칸 띄우고 붙여넣기)
rest_api_key = "ac1021e5158752b266d101001cb1eea0"

# 주소 → 위도/경도 변환 함수 정의
def lat_long(address):
    url = "https://dapi.kakao.com/v2/local/search/address.json?query=" + address
    headers = {"Authorization": "KakaoAK " + rest_api_key}

    try:
        response = requests.get(url, headers=headers)
        json_result = response.json()

        # 응답 확인 (디버깅용)
        print(json.dumps(json_result, indent=4, ensure_ascii=False))

        # 결과가 존재할 경우
        if 'documents' in json_result and len(json_result['documents']) > 0:
            address_xy = json_result['documents'][0]['address']
            return float(address_xy['x']), float(address_xy['y'])  # (경도, 위도)
        else:
            print("주소 검색 결과 없음")
            return None, None

    except Exception as e:
        print("에러 발생:", e)
        return None, None

# 테스트
address = "서울특별시 강서구 화곡로61길 100"
x, y = lat_long(address)
if x and y:
    print(f"주소: {address}")
    print(f"경도(x): {x}, 위도(y): {y}")
else:
    print("좌표를 가져오지 못했습니다.")