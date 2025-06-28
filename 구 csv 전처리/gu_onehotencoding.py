import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor  # 랜덤 포레스트 회귀 모델
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler  # 표준화를 위한 모듈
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

# 특성 준비
features = data[['날짜','평균기온','최저기온', '최고기온','강수여부', '물가지수','공휴일']].values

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

# 데이터 준비 (종속 변수)
y = data['물동량'].values.reshape(-1, 1)  # 종속 변수 (예측할 값)

# 2023년 11월 20일 데이터를 따로 분리 (훈련에 포함시키지 않음)
nov_20_data = data[data['날짜'] == 20231120]

# 2023년 11월 20일에 해당하는 X와 y 데이터를 분리
nov_20_features = nov_20_data[['날짜', '평균기온', '최저기온', '최고기온', '강수여부', '물가지수', '공휴일']].values
nov_20_gu_encoded = encoder.transform(clf.predict(nov_20_data[['위도', '경도']].values).reshape(-1, 1))
nov_20_X = np.concatenate([nov_20_features, nov_20_gu_encoded], axis=1)
nov_20_y = nov_20_data['물동량'].values.reshape(-1, 1)  # 종속 변수 (예측할 값)

# 2023년 11월 20일 데이터는 훈련/테스트 데이터에서 제외
X_all = data[data['날짜'] != 20231120][['날짜','평균기온','최저기온', '최고기온','강수여부', '물가지수','공휴일']].values
X_gu_encoded = encoder.transform(clf.predict(data[data['날짜'] != 20231120][['위도', '경도']].values).reshape(-1, 1))
X_all_encoded = np.concatenate([X_all, X_gu_encoded], axis=1)
y_all = data[data['날짜'] != 20231120]['물동량'].values.reshape(-1, 1)  # 종속 변수 (예측할 값)

# 데이터 표준화 (각 특성의 평균을 0, 표준편차를 1로 맞추기)
scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_standardized = scaler_X.fit_transform(X_all_encoded)
y_standardized = scaler_y.fit_transform(y_all)

# 훈련 데이터와 테스트 데이터 나누기
X_train, X_test, y_train, y_test = train_test_split(X_standardized, y_standardized, test_size=0.2, random_state=42)

# 랜덤 포레스트 회귀 모델 학습
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)

# 모델 학습
rf_model.fit(X_train, y_train)

# 예측
y_pred_rf = rf_model.predict(X_test)

# MSE 계산
mse_rf_standardized = mean_squared_error(y_test, y_pred_rf)
r2_rf = r2_score(y_test, y_pred_rf)
mae = mean_absolute_error(y_test, y_pred_rf)
rmse = np.sqrt(mse_rf_standardized)

# 모델 성능 평가
print(f'MSE (Random Forest, Standardized): {mse_rf_standardized}')
print(f'R2 (Random Forest, Standardized): {r2_rf}')
print(f'MAE: {mae:.2f}')
print(f'RMSE: {rmse:.2f}')

# 2023년 11월 20일에 대한 예측
nov_20_scaled = scaler_X.transform(nov_20_X)  # 2023년 11월 20일 데이터 스케일링
nov_20_pred = rf_model.predict(nov_20_scaled)  # 예측

# 예측값을 정수형으로 변환
nov_20_pred_int = np.round(nov_20_pred).astype(int)  # 반올림 후 정수형으로 변환

# 예측된 결과를 역변환 (물동량)
nov_20_data['예측 물동량'] = scaler_y.inverse_transform(nov_20_pred_int.reshape(-1, 1)).astype(int)  # 1D -> 2D 변환 후 역변환

# 2023년 11월 20일 예측 결과 출력
print("\n2023년 11월 20일 예측 결과:")

# 예측 결과 출력 (열 너비를 맞추어 출력)
print(nov_20_data[['구 명', '물동량', '예측 물동량']].to_string(index=False))
