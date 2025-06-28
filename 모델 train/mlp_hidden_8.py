import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder

# 데이터 읽기
file_path = 'data_filtered.csv'
data = pd.read_csv(file_path, encoding='euc-kr')

label_encoder = LabelEncoder()
data['구 명'] = label_encoder.fit_transform(data['구 명'])

# 데이터 준비 (구 명은 레이블 인코딩을 해야 함)
X = data[['평균기온', '최고기온', '일강수량(mm)', '최대 풍속(m/s)', '물가지수', '구 명']].values  # 독립 변수들
y = data['물동량'].values  # 종속 변수 (예측할 값)

# 데이터 표준화 (각 특성의 평균을 0, 표준편차를 1로 맞추기)
scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_standardized = scaler_X.fit_transform(X)
y_standardized = scaler_y.fit_transform(y.reshape(-1, 1))  # y는 (n_samples, 1) 형태로 변환

# 훈련 데이터와 테스트 데이터 나누기
X_train, X_test, y_train, y_test = train_test_split(X_standardized, y_standardized, test_size=0.2, random_state=42)

# 파라미터 설정
input_size = X_train.shape[1]  # 입력 크기 (특성의 수)
hidden_size = 128  # 각 은닉층의 노드 수 (각 층마다 128개)
output_size = 1  # 출력 크기 (물동량 예측)

# 각 히든 레이어와 출력층의 가중치 초기화
w1 = np.random.randn(input_size, hidden_size) * 0.01
b1 = np.zeros((1, hidden_size))

w2 = np.random.randn(hidden_size, hidden_size) * 0.01  # 두 번째 히든 레이어
b2 = np.zeros((1, hidden_size))

w3 = np.random.randn(hidden_size, hidden_size) * 0.01  # 세 번째 히든 레이어
b3 = np.zeros((1, hidden_size))

w4 = np.random.randn(hidden_size, hidden_size) * 0.01  # 네 번째 히든 레이어
b4 = np.zeros((1, hidden_size))

w5 = np.random.randn(hidden_size, hidden_size) * 0.01  # 다섯 번째 히든 레이어
b5 = np.zeros((1, hidden_size))

w6 = np.random.randn(hidden_size, hidden_size) * 0.01  # 여섯 번째 히든 레이어
b6 = np.zeros((1, hidden_size))

w7 = np.random.randn(hidden_size, hidden_size) * 0.01  # 일곱 번째 히든 레이어
b7 = np.zeros((1, hidden_size))

w8 = np.random.randn(hidden_size, hidden_size) * 0.01  # 여덟 번째 히든 레이어
b8 = np.zeros((1, hidden_size))

w9 = np.random.randn(hidden_size, output_size) * 0.01  # 출력층
b9 = np.zeros((1, output_size))

# 활성화 함수 정의
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def relu(z):
    return np.maximum(0, z)

def sigmoid_prime(z):
    return z * (1 - z)

def relu_prime(z):
    return (z > 0).astype(float)

# 순전파 (Forward Propagation)
def forward_prop(X, w1, b1, w2, b2, w3, b3, w4, b4, w5, b5, w6, b6, w7, b7, w8, b8, w9, b9):
    z1 = np.dot(X, w1) + b1
    h1 = relu(z1)
    z2 = np.dot(h1, w2) + b2
    h2 = relu(z2)
    z3 = np.dot(h2, w3) + b3
    h3 = relu(z3)
    z4 = np.dot(h3, w4) + b4
    h4 = relu(z4)
    z5 = np.dot(h4, w5) + b5
    h5 = relu(z5)
    z6 = np.dot(h5, w6) + b6
    h6 = relu(z6)
    z7 = np.dot(h6, w7) + b7
    h7 = relu(z7)
    z8 = np.dot(h7, w8) + b8
    h8 = relu(z8)
    z9 = np.dot(h8, w9) + b9
    y_hat = sigmoid(z9)
    return z1, h1, z2, h2, z3, h3, z4, h4, z5, h5, z6, h6, z7, h7, z8, h8, z9, y_hat

# 역전파 (Backpropagation)
def back_prop(X, y, z1, h1, z2, h2, z3, h3, z4, h4, z5, h5, z6, h6, z7, h7, z8, h8, y_hat, w1, w2, w3, w4, w5, w6, w7, w8, w9):
    m = X.shape[0]  # 배치 크기
    
    # 출력층 오차
    dz9 = y_hat - y
    dw9 = np.dot(h8.T, dz9) / m
    db9 = np.sum(dz9, axis=0, keepdims=True) / m
    
    # 여덟 번째 히든층 오차
    dz8 = np.dot(dz9, w9.T) * relu_prime(z8)
    dw8 = np.dot(h7.T, dz8) / m
    db8 = np.sum(dz8, axis=0, keepdims=True) / m

    # 나머지 은닉층에 대해 같은 방식으로 계산
    dz7 = np.dot(dz8, w8.T) * relu_prime(z7)
    dw7 = np.dot(h6.T, dz7) / m
    db7 = np.sum(dz7, axis=0, keepdims=True) / m
    
    dz6 = np.dot(dz7, w7.T) * relu_prime(z6)
    dw6 = np.dot(h5.T, dz6) / m
    db6 = np.sum(dz6, axis=0, keepdims=True) / m

    dz5 = np.dot(dz6, w6.T) * relu_prime(z5)
    dw5 = np.dot(h4.T, dz5) / m
    db5 = np.sum(dz5, axis=0, keepdims=True) / m
    
    dz4 = np.dot(dz5, w5.T) * relu_prime(z4)
    dw4 = np.dot(h3.T, dz4) / m
    db4 = np.sum(dz4, axis=0, keepdims=True) / m
    
    dz3 = np.dot(dz4, w4.T) * relu_prime(z3)
    dw3 = np.dot(h2.T, dz3) / m
    db3 = np.sum(dz3, axis=0, keepdims=True) / m

    dz2 = np.dot(dz3, w3.T) * relu_prime(z2)
    dw2 = np.dot(h1.T, dz2) / m
    db2 = np.sum(dz2, axis=0, keepdims=True) / m

    dz1 = np.dot(dz2, w2.T) * relu_prime(z1)
    dw1 = np.dot(X.T, dz1) / m
    db1 = np.sum(dz1, axis=0, keepdims=True) / m

    return dw1, db1, dw2, db2, dw3, db3, dw4, db4, dw5, db5, dw6, db6, dw7, db7, dw8, db8, dw9, db9

# 모델 학습
lr = 0.01  # 학습률
epochs = 1000  # 학습 반복 횟수

# 훈련
for epoch in range(epochs):
    # 순전파
    y_hat = forward_prop(X_train, w1, b1, w2, b2, w3, b3, w4, b4, w5, b5, w6, b6, w7, b7, w8, b8, w9, b9)

    # 손실 계산
    loss = np.mean((y_hat - y_train) ** 2)  # MSE (Mean Squared Error)
    
    # 역전파
    dw1, db1, dw2, db2, dw3, db3, dw4, db4, dw5, db5, dw6, db6, dw7, db7, dw8, db8, dw9, db9 = back_prop(X_train, y_train, y_hat, w1, w2, w3, w4, w5, w6, w7, w8, w9)

    # 가중치 업데이트
    w1 -= lr * dw1
    b1 -= lr * db1
    w2 -= lr * dw2
    b2 -= lr * db2
    w3 -= lr * dw3
    b3 -= lr * db3
    w4 -= lr * dw4
    b4 -= lr * db4
    w5 -= lr * dw5
    b5 -= lr * db5
    w6 -= lr * dw6
    b6 -= lr * db6
    w7 -= lr * dw7
    b7 -= lr * db7
    w8 -= lr * dw8
    b8 -= lr * db8
    w9 -= lr * dw9
    b9 -= lr * db9

    if epoch % 100 == 0:
        print(f"Epoch {epoch}/{epochs}, Loss: {loss:.4f}")

# 예측
y_pred_train = forward_prop(X_train, w1, b1, w2, b2, w3, b3, w4, b4, w5, b5, w6, b6, w7, b7, w8, b8, w9, b9)[0]
y_pred_test = forward_prop(X_test, w1, b1, w2, b2, w3, b3, w4, b4, w5, b5, w6, b6, w7, b7, w8, b8, w9, b9)[0]

# 성능 평가 (MSE와 R2)
train_mse = np.mean((y_pred_train.flatten() - y_train) ** 2)
test_mse = np.mean((y_pred_test.flatten() - y_test) ** 2)

train_r2 = 1 - (np.sum((y_train - y_pred_train.flatten()) ** 2) / np.sum((y_train - np.mean(y_train)) ** 2))
test_r2 = 1 - (np.sum((y_test - y_pred_test.flatten()) ** 2) / np.sum((y_test - np.mean(y_test)) ** 2))

print(f"Training MSE: {train_mse:.4f}")
print(f"Testing MSE: {test_mse:.4f}")
print(f"Training R2: {train_r2:.4f}")
print(f"Testing R2: {test_r2:.4f}")
