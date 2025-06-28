import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split

# 데이터 로딩 및 전처리
df = pd.read_csv("data_filtered_01.csv", encoding="cp949")
df = df[df['날짜'] != 20231120]
feature_cols = ['공휴일',	'최저기온',	'최고기온',	'평균기온',	'강수여부',	'최대 풍속(m/s)',	'일 최심신적설(cm)'	,'물가지수'	,'위도'	,'경도']
X_base = df[feature_cols].values
region = df[['구 명']]
encoder = OneHotEncoder(sparse_output=False)
region_encoded = encoder.fit_transform(region)
X = np.concatenate([X_base, region_encoded], axis=1)
y = df['물동량'].values.reshape(-1, 1)

X_scaler = StandardScaler()
y_scaler = StandardScaler()
X_scaled = X_scaler.fit_transform(X)
y_scaled = y_scaler.fit_transform(y)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_scaled, test_size=0.2, random_state=42)

# 활성화 함수
def leaky_relu(x, alpha=0.01):
    return np.where(x > 0, x, alpha * x)

def leaky_relu_prime(x, alpha=0.01):
    return np.where(x > 0, 1, alpha)

def xavier_init(in_dim, out_dim):
    limit = np.sqrt(6 / (in_dim + out_dim))
    return np.random.uniform(-limit, limit, (in_dim, out_dim))

# 모델 구조 및 초기화
layer_dims = [X_train.shape[1], 512, 256, 128, 64, 32, 1]
dropout_rate = 0.1
weights = [xavier_init(layer_dims[i], layer_dims[i+1]) for i in range(len(layer_dims) - 1)]
biases = [np.zeros((1, layer_dims[i+1])) for i in range(len(layer_dims) - 1)]

# Adam 변수 초기화
m_w = [np.zeros_like(w) for w in weights]
v_w = [np.zeros_like(w) for w in weights]
m_b = [np.zeros_like(b) for b in biases]
v_b = [np.zeros_like(b) for b in biases]
t = 1  # 시간 스텝

# 순전파
def forward(x, training=True):
    activations = [x]
    zs = []
    dropout_masks = []

    for i in range(len(weights) - 1):
        z = activations[-1] @ weights[i] + biases[i]
        a = leaky_relu(z)
        if training:
            mask = (np.random.rand(*a.shape) > dropout_rate).astype(float)
            a *= mask
            a /= (1 - dropout_rate)
            dropout_masks.append(mask)
        else:
            dropout_masks.append(None)
        zs.append(z)
        activations.append(a)

    z = activations[-1] @ weights[-1] + biases[-1]
    zs.append(z)
    activations.append(z)
    dropout_masks.append(None)
    return zs, activations, dropout_masks

# 역전파
def backward(zs, activations, y_true, dropout_masks):
    m = y_true.shape[0]
    grads_w = [None] * len(weights)
    grads_b = [None] * len(biases)

    delta = activations[-1] - y_true
    grads_w[-1] = activations[-2].T @ delta / m
    grads_b[-1] = np.sum(delta, axis=0, keepdims=True) / m

    for l in range(2, len(weights)+1):
        z = zs[-l]
        delta = (delta @ weights[-l+1].T) * leaky_relu_prime(z)
        if dropout_masks[-l] is not None:
            delta *= dropout_masks[-l]
            delta /= (1 - dropout_rate)
        grads_w[-l] = activations[-l-1].T @ delta / m
        grads_b[-l] = np.sum(delta, axis=0, keepdims=True) / m

    return grads_w, grads_b

# 학습
epochs = 100
lr = 0.001
beta1 = 0.9
beta2 = 0.999
eps = 1e-8
batch_size = 32

for epoch in range(epochs):
    permutation = np.random.permutation(X_train.shape[0])
    X_train = X_train[permutation]
    y_train = y_train[permutation]

    for i in range(0, X_train.shape[0], batch_size):
        x_batch = X_train[i:i+batch_size]
        y_batch = y_train[i:i+batch_size]

        zs, activations, dropout_masks = forward(x_batch, training=True)
        grads_w, grads_b = backward(zs, activations, y_batch, dropout_masks)

        for j in range(len(weights)):
            # 모멘텀 및 보정
            m_w[j] = beta1 * m_w[j] + (1 - beta1) * grads_w[j]
            v_w[j] = beta2 * v_w[j] + (1 - beta2) * (grads_w[j] ** 2)
            m_b[j] = beta1 * m_b[j] + (1 - beta1) * grads_b[j]
            v_b[j] = beta2 * v_b[j] + (1 - beta2) * (grads_b[j] ** 2)

            m_w_hat = m_w[j] / (1 - beta1 ** t)
            v_w_hat = v_w[j] / (1 - beta2 ** t)
            m_b_hat = m_b[j] / (1 - beta1 ** t)
            v_b_hat = v_b[j] / (1 - beta2 ** t)

            weights[j] -= lr * m_w_hat / (np.sqrt(v_w_hat) + eps)
            biases[j] -= lr * m_b_hat / (np.sqrt(v_b_hat) + eps)
        t += 1

    # 검증
    _, test_activations, _ = forward(X_test, training=False)
    test_pred = test_activations[-1]
    mse = np.mean((test_pred - y_test) ** 2)
    print(f"Epoch {epoch+1:3d} | Test MSE: {mse:.4f}")
