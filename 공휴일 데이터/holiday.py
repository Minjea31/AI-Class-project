import requests
import pandas as pd
from datetime import datetime
import xml.etree.ElementTree as ET

# 기본 설정
service_key = "s2pwNYTwm2SNBlQTBjL57lgnVaJgxhfotFFClvgNEc8YD5Uxjmt3xh9Rx8D11BW+xdmA0V0tk4W1qPJcPKo5LA=="
url = "http://apis.data.go.kr/B090041/openapi/service/SpcdeInfoService/getRestDeInfo"

years = range(2018, 2024)  # 2015~2024
all_results = []

for year in years:
    results = []
    for month in range(1, 13):
        params = {
            'ServiceKey': service_key,
            'solYear': year,
            'solMonth': f"{month:02d}"
        }

        response = requests.get(url, params=params)
        if response.status_code != 200:
            print(f"[{year}-{month}] 요청 실패:", response.status_code)
            continue

        try:
            root = ET.fromstring(response.text)
            items = root.findall(".//item")
            for item in items:
                locdate = item.find("locdate")
                if locdate is not None:
                    date_str = locdate.text.strip()
                    date_formatted = datetime.strptime(date_str, "%Y%m%d").date()
                    results.append(date_formatted)
        except Exception as e:
            print(f"[{year}-{month}] XML 파싱 오류:", e)
            continue

    # 날짜별 전체 1년치 생성
    start_date = datetime(year, 1, 1)
    end_date = datetime(year, 12, 31)
    all_dates = pd.date_range(start=start_date, end=end_date)
    df = pd.DataFrame({'date': all_dates})

    # 공휴일 여부
    df['is_holiday'] = df['date'].isin(pd.to_datetime(results)).astype(int)

    # 주말 포함 (토: 5, 일: 6)
    df['is_weekend'] = df['date'].dt.weekday.isin([5, 6]).astype(int)

    # 공휴일 또는 주말이면 1
    df['is_holiday'] = ((df['is_holiday'] == 1) | (df['is_weekend'] == 1)).astype(int)
    df = df.drop(columns=['is_weekend'])

    all_results.append(df)

# 모든 연도 합치기
final_df = pd.concat(all_results, ignore_index=True)
final_df.to_csv("holidays_2015_2024_with_weekends.csv", index=False)
print("✅ 주말 포함 모든 공휴일 CSV 저장 완료")
