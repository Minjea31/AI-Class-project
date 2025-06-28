# ANN_project.py 내용을 keras 없이 numpy 기반 수동 구현 방식으로 변환
# mlp_hidden_8.py 스타일 적용

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_squared_error

# ----------------------------
# 데이터 전처리
# ----------------------------
df = pd.read_csv("/home/jun/code/AI/data.csv", encoding="cp949")

# 날짜 나누기
df['날짜'] = df['날짜'].astype(str)
df['년'] = df['날짜'].str[:4].astype(int)
df['월'] = df['날짜'].str[4:6].astype(int)
df['일'] = df['날짜'].str[6:8].astype(int)

# 구 명 인코딩
label_encoder = LabelEncoder()
df['구 명'] = label_encoder.fit_transform(df['구 명'])

# 입력/출력 정의
X = df[['물가지수', '공휴일', '년', '월', '일', '최저기온', '최고기온', '일강수량(mm)', '구 명']].values
y = df['물동량'].values.reshape(-1, 1)

# 정규화
scaler_X = StandardScaler()
scaler_y = StandardScaler()
X_scaled = scaler_X.fit_transform(X)
y_scaled = scaler_y.fit_transform(y)

# 학습/테스트 분할
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_scaled, test_size=0.2, random_state=42)

# ----------------------------
# ANN 수동 구현 (8 hidden layers)
# ----------------------------
input_size = X_train.shape[1]
hidden_size = 64
output_size = 1

# 가중치 초기화
weights = {}
for i in range(1, 9):
    weights[f'w{i}'] = np.random.randn(input_size if i == 1 else hidden_size, hidden_size) * 0.01
    weights[f'b{i}'] = np.zeros((1, hidden_size))
weights['w9'] = np.random.randn(hidden_size, output_size) * 0.01
weights['b9'] = np.zeros((1, output_size))

# 활성화 함수
def relu(x): return np.maximum(0, x)
def relu_prime(x): return (x > 0).astype(float)

def forward_prop(X, weights):
    Z, A = {}, {}
    Z['z1'] = X @ weights['w1'] + weights['b1']
    A['h1'] = relu(Z['z1'])
    for i in range(2, 9):
        Z[f'z{i}'] = A[f'h{i-1}'] @ weights[f'w{i}'] + weights[f'b{i}']
        A[f'h{i}'] = relu(Z[f'z{i}'])
    Z['z9'] = A['h8'] @ weights['w9'] + weights['b9']
    return Z['z9'], Z, A

def back_prop(X, y, y_hat, Z, A, weights):
    m = X.shape[0]
    grads = {}
    dz = (y_hat - y)
    grads['dw9'] = A['h8'].T @ dz / m
    grads['db9'] = np.sum(dz, axis=0, keepdims=True) / m
    for i in reversed(range(1, 9)):
        dz = (dz @ weights[f'w{i+1}'].T) * relu_prime(Z[f'z{i}'])
        grads[f'dw{i}'] = (X.T @ dz / m) if i == 1 else (A[f'h{i-1}'].T @ dz / m)
        grads[f'db{i}'] = np.sum(dz, axis=0, keepdims=True) / m
    return grads

# 학습 루프
lr = 0.01
epochs = 300
for epoch in range(epochs):
    y_hat, Z, A = forward_prop(X_train, weights)
    loss = np.mean((y_hat - y_train) ** 2)
    grads = back_prop(X_train, y_train, y_hat, Z, A, weights)
    for i in range(1, 10):
        weights[f'w{i}'] -= lr * grads[f'dw{i}']
        weights[f'b{i}'] -= lr * grads[f'db{i}']
    if epoch % 50 == 0 or epoch == epochs - 1:
        print(f"Epoch {epoch+1}/{epochs}, Loss: {loss:.5f}")

# 예측 및 평가
y_pred_test, _, _ = forward_prop(X_test, weights)
y_pred_real = scaler_y.inverse_transform(y_pred_test)
y_true_real = scaler_y.inverse_transform(y_test)
rmse = np.sqrt(mean_squared_error(y_true_real, y_pred_real))
print(f"최종 RMSE: {rmse:.2f}")
