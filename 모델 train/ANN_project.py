import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# 데이터 불러오기
df = pd.read_csv("data.csv", encoding="cp949")

# 입력 변수 및 타깃 선택
feature_cols = ['공휴일', '최저기온', '최고기온', '평균기온',
                '일강수량(mm)', '최대 풍속(m/s)', '일 최심신적설(cm)',
                '물가지수', '위도', '경도']
X_base = df[feature_cols]
region = df[['구 명']]
y = df['물동량'].values.reshape(-1, 1)

# 구 명 One-hot 인코딩
encoder = OneHotEncoder(sparse_output=False)
region_encoded = encoder.fit_transform(region)
X = np.concatenate([X_base.values, region_encoded], axis=1)

# 정규화 및 분할
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_scaler = StandardScaler()
y_scaler = StandardScaler()
X_train_scaled = X_scaler.fit_transform(X_train)
X_test_scaled = X_scaler.transform(X_test)
y_train_scaled = y_scaler.fit_transform(y_train)

# 모델 구성 및 학습
model = Sequential([
    Dense(64, activation='relu', input_shape=(X_train_scaled.shape[1],)),
    Dense(64, activation='relu'),
    Dense(1)
])
model.compile(optimizer='adam', loss='mse')
model.fit(X_train_scaled, y_train_scaled, epochs=20, batch_size=32)

# 예측 및 평가
y_pred_scaled = model.predict(X_test_scaled)
y_pred_real = y_scaler.inverse_transform(y_pred_scaled)
rmse = np.sqrt(mean_squared_error(y_test, y_pred_real))
print(f"ANN 실물동량 RMSE: {rmse:.2f}")