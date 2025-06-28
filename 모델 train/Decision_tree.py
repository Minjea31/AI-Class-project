import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import plot_tree

# 1. 데이터 불러오기
df = pd.read_csv("/home/jun/code/AI/data.csv", encoding="cp949")

# 2. Label Encoding
label_encoder = LabelEncoder()
df['구 명 인코딩'] = label_encoder.fit_transform(df['구 명'])

# 3. 입력(X), 출력(y) 정의
X = df[['위도', '경도']].values
y = df['구 명 인코딩'].values

# 4. 스케일링 (선택사항, 트리 기반 모델은 필수 아님)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 5. 훈련/테스트 분할
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# 6. 모델 정의 및 학습
clf = DecisionTreeClassifier(max_depth=15, random_state=42)
clf.fit(X_train, y_train)
