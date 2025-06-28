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

#################################################################################################


# 1. 날짜 20231120 데이터만 따로 분리

df = pd.read_csv("data_filtered_01.csv", encoding="cp949")
df = df[df['날짜'] == 20231120]

# 2. 동일한 전처리
X_base_20 = df_20231120[feature_cols].values
region_20 = df_20231120[['구 명']]
region_encoded_20 = encoder.transform(region_20)  # 기존 encoder 사용
X_20 = np.concatenate([X_base_20, region_encoded_20], axis=1)

X_20_scaled = X_scaler.transform(X_20)  # 학습 때 쓰인 scaler로 정규화

# 3. 모델 추론 (forward only)
_, activations_20, _ = forward(X_20_scaled, training=False)
y_pred_scaled = activations_20[-1]

# 4. 정답, 예측값 역정규화
y_pred_real = y_scaler.inverse_transform(y_pred_scaled)
y_real = df_20231120[['물동량']].values

# 5. 결과 DataFrame 생성
result_df = pd.DataFrame({
    "날짜": df_20231120['날짜'].values,
    "구 명": df_20231120['구 명'].values,
    "실제 물동량": y_real.flatten(),
    "예측 물동량": y_pred_real.flatten()
})

# 6. CSV 저장
result_df.to_csv("prediction_20231120.csv", index=False, encoding='utf-8-sig')

print("[INFO] 20231120 예측 결과가 prediction_20231120.csv 로 저장되었습니다.")






###################################################################################################################
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import pandas as pd
import numpy as np

# 한글 폰트 설정
#font_path = '/usr/share/fonts/truetype/nanum/NanumGothic.ttf'
#font_prop = fm.FontProperties(fname=font_path)

#plt.rcParams['font.family'] = font_prop.get_name()
plt.rcParams['axes.unicode_minus'] = False

# shp 파일 읽기
shp_path = 'LARD_ADM_SECT_SGG_11_202505.shp'
gdf = gpd.read_file(shp_path, encoding='euc-kr')
print(gdf.columns)
# CSV 데이터 읽기 (업로드된 경로에 맞게)
csv_path = 'prediction_20231120.csv'
df = pd.read_csv(csv_path, encoding='utf-8')

# 원하는 날짜 데이터 필터링 (예: 2020년 12월 31일)


# shp에 물동량 데이터 병합 (left join)
# shp의 구 이름과 매칭 위해 "서울특별시 " 제거
gdf['구명'] = gdf['SGG_NM'].str.replace("서울특별시 ", "")
gdf = gdf.merge(df, how='left', left_on='구명', right_on='구 명')


# 물동량에 따른 색상 매핑 - 연한 초록~진한 초록
vmin = gdf['예측 물동량'].min()
vmax = gdf['예측 물동량'].max()

cmap = plt.cm.Greens
gdf['color'] = gdf['예측 물동량'].apply(lambda x: cmap((x - vmin) / (vmax - vmin)) if vmax > vmin else cmap(0))

# 지도 그리기
fig, ax = plt.subplots(figsize=(30, 30))
gdf.plot(ax=ax, color=gdf['color'], edgecolor='black')

# 구 이름과 물동량 같이 표시
for idx, row in gdf.iterrows():
    centroid = row.geometry.centroid
    text_str = f"{row['구 명']}\n{int(row['예측 물동량']):,}"
    ax.text(centroid.x, centroid.y, text_str,
            fontsize=15, ha='center', fontweight='bold')

plt.title(f"서울시 구별 택배 물량 분포", fontsize=20)
plt.axis('off')
plt.show()