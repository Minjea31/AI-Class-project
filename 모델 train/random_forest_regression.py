import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder  # 레이블 인코딩
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

# 데이터 읽기 (euc-kr 인코딩으로)
file_path = 'modified_data.csv'
data = pd.read_csv(file_path, encoding='euc-kr')

label_encoder = LabelEncoder()
data['구 명 인코딩'] = label_encoder.fit_transform(data['구 명'])

# 3. 입력(X), 출력(y) 정의
X = data[['위도', '경도']].values
y = data['구 명 인코딩'].values

# 4. 스케일링 (선택사항, 트리 기반 모델은 필수 아님)
#scaler = StandardScaler()
#X_scaled = scaler.fit_transform(X)

# 5. 훈련/테스트 분할
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 6. 모델 정의 및 학습
clf = DecisionTreeClassifier(max_depth=300, random_state=42)
clf.fit(X_train, y_train)


# 1. 예측된 구 명 인코딩 (전체 데이터 대상)
gu_pred_all = clf.predict(data[['위도', '경도']].values).reshape(-1, 1)

# 2. One-Hot 인코딩
encoder = OneHotEncoder(sparse_output=False)
gu_encoded = encoder.fit_transform(gu_pred_all)

# 3. 구 이름 복원 (문자열)
gu_labels = label_encoder.inverse_transform(encoder.categories_[0].astype(int))

# 4. 컬럼 이름 생성
column_names = [f'구 명_{gu}' for gu in gu_labels]

# 5. DataFrame으로 변환해서 기존 데이터에 병합
gu_encoded_df = pd.DataFrame(gu_encoded, columns=column_names, index=data.index)
data_combined = pd.concat([data, gu_encoded_df], axis=1)

# 6. 저장
output_path = "modified_data_with_gu_encoding.csv"
data_combined.to_csv(output_path, encoding='euc-kr', index=False)

data = pd.read_csv(output_path, encoding='euc-kr')

# 사용할 특성 정의
feature_columns = ['평균기온', '최저기온', '최고기온', '강수여부', '물가지수',
                   '공휴일', '구 명_강남구', '구 명_강동구', '구 명_강북구', '구 명_강서구',
                   '구 명_관악구', '구 명_광진구', '구 명_구로구', '구 명_금천구', '구 명_노원구',
                   '구 명_도봉구', '구 명_동대문구', '구 명_동작구', '구 명_마포구', '구 명_서대문구',
                   '구 명_서초구', '구 명_성동구', '구 명_성북구', '구 명_송파구', '구 명_양천구',
                   '구 명_영등포구', '구 명_용산구', '구 명_은평구', '구 명_종로구', '구 명_중구', '구 명_중랑구']

# 날짜 특성 제외 및 특정 날짜 데이터 분리
X_all = data[data['날짜'] != 20231120][feature_columns]
y_all = data[data['날짜'] != 20231120]['물동량']

nov_20_data = data[data['날짜'] == 20231120].copy()
nov_20_features = nov_20_data[feature_columns]

# 데이터 표준화
scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_standardized = scaler_X.fit_transform(X_all)
y_standardized = scaler_y.fit_transform(y_all.values.reshape(-1, 1)).ravel()

# 훈련 및 테스트 데이터 분할
X_train, X_test, y_train, y_test = train_test_split(
    X_standardized, y_standardized, test_size=0.2, random_state=42)

# 랜덤 포레스트 모델 학습
rf_model = RandomForestRegressor(n_estimators=1000, random_state=42)
rf_model.fit(X_train, y_train)

# 테스트 데이터 예측
y_pred_rf = rf_model.predict(X_test)

# 모델 성능 평가
mse_rf_standardized = mean_squared_error(y_test, y_pred_rf)
r2_rf = r2_score(y_test, y_pred_rf)
mae = mean_absolute_error(y_test, y_pred_rf)
rmse = np.sqrt(mse_rf_standardized)

print(f'MSE (표준화된 상태): {mse_rf_standardized:.4f}')
print(f'R2 (표준화된 상태): {r2_rf:.4f}')
print(f'MAE (표준화된 상태): {mae:.4f}')
print(f'RMSE (표준화된 상태): {rmse:.4f}')

# 2023년 11월 20일 예측
nov_20_scaled = scaler_X.transform(nov_20_features)
nov_20_pred = rf_model.predict(nov_20_scaled)

# 예측값 역변환
nov_20_pred_actual = scaler_y.inverse_transform(nov_20_pred.reshape(-1, 1)).ravel()

# 예측 결과 저장
nov_20_data['예측 물동량'] = np.round(nov_20_pred_actual).astype(int)
nov_20_data['오차'] = np.abs(((nov_20_data['물동량'] - nov_20_data['예측 물동량']) / nov_20_data['물동량']) * 100)
# '구명'과 '예측 물동량'만 포함된 데이터프레임 생성
gu_pred_df = nov_20_data[['구 명', '예측 물동량']].copy()

# CSV로 저장
gu_pred_df.to_csv('gu_predicted_muldongyang.csv', encoding='euc-kr', index=False)

# 결과 출력
print("\n2023년 11월 20일 예측 결과:")
print(nov_20_data[['구 명', '물동량', '예측 물동량', '오차']].to_string(index=False))
