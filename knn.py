# load_inspect.py
import pandas as pd

df = pd.read_csv("Iris.csv")
print("Shape:", df.shape)
print(df.head())
print("\nInfo:")
print(df.info())
print("\nMissing values per column:")
print(df.isnull().sum())
print("\nClass counts:")
print(df['Species'].value_counts())

# step4_preprocess.py
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("Iris.csv")

# Drop Id if present
if 'Id' in df.columns:
    df = df.drop(columns=['Id'])

# Features and target
X = df[['SepalLengthCm','SepalWidthCm','PetalLengthCm','PetalWidthCm']].values
y_raw = df['Species'].values

# Encode species to integers
le = LabelEncoder()
y = le.fit_transform(y_raw)   # maps species names to 0,1,2

print("Classes:", list(le.classes_))

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# You can save scaler later with joblib

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

print("Train shape:", X_train.shape, "Test shape:", X_test.shape)

from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

y_pred = knn.predict(X_test)

acc = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred, target_names=le.classes_)

print("Accuracy:", acc)
print("Confusion matrix:\n", cm)
print("Classification report:\n", report)

import matplotlib.pyplot as plt
from sklearn.model_selection import cross_val_score
import numpy as np

k_list = range(1, 26)
test_accuracies = []
cv_scores = []

for k in k_list:
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)
    test_accuracies.append(model.score(X_test, y_test))
    # 5-fold cross validation on full training set to see generalization
    cv = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
    cv_scores.append(cv.mean())

plt.figure(figsize=(8,5))
plt.plot(k_list, test_accuracies, marker='o', label='Test accuracy')
plt.plot(k_list, cv_scores, marker='x', label='CV accuracy (train)')
plt.xlabel('k (n_neighbors)')
plt.ylabel('Accuracy')
plt.title('K value vs Accuracy')
plt.legend()
plt.grid(True)
plt.show()

import seaborn as sns
plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt='d', xticklabels=le.classes_, yticklabels=le.classes_)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix (K=5)')
plt.show()

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

# choose two features
X2 = df[['PetalLengthCm','PetalWidthCm']].values
# scale
from sklearn.preprocessing import StandardScaler
sc2 = StandardScaler()
X2_scaled = sc2.fit_transform(X2)
# label
y2 = le.transform(df['Species'])

# split
X2_train, X2_test, y2_train, y2_test = train_test_split(X2_scaled, y2, test_size=0.2, random_state=42, stratify=y2)

# train KNN on 2 features
knn2 = KNeighborsClassifier(n_neighbors=5)
knn2.fit(X2_train, y2_train)

# mesh
h = 0.02
x_min, x_max = X2_scaled[:, 0].min() - 1, X2_scaled[:, 0].max() + 1
y_min, y_max = X2_scaled[:, 1].min() - 1, X2_scaled[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
grid = np.c_[xx.ravel(), yy.ravel()]

Z = knn2.predict(grid)
Z = Z.reshape(xx.shape)

cmap_light = ListedColormap(['#FFAAAA', '#AAFFAA', '#AAAAFF'])
cmap_bold  = ListedColormap(['#FF0000', '#00AA00', '#0000FF'])

plt.figure(figsize=(8,6))
plt.contourf(xx, yy, Z, cmap=cmap_light, alpha=0.6)
plt.scatter(X2_scaled[:, 0], X2_scaled[:, 1], c=y2, cmap=cmap_bold, edgecolor='k', s=40)
plt.xlabel('PetalLength (scaled)')
plt.ylabel('PetalWidth (scaled)')
plt.title('Decision surface (Petal features) - K=5')
plt.show()

from sklearn.decomposition import PCA

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)  # X_scaled from Step 4B

X_pca_train, X_pca_test, y_pca_train, y_pca_test = train_test_split(
    X_pca, y, test_size=0.2, random_state=42, stratify=y
)

knn_pca = KNeighborsClassifier(n_neighbors=5)
knn_pca.fit(X_pca_train, y_pca_train)

# mesh for PCA space
x_min, x_max = X_pca[:,0].min() - 1, X_pca[:,0].max() + 1
y_min, y_max = X_pca[:,1].min() - 1, X_pca[:,1].max() + 1
xx, yy = np.meshgrid(np.linspace(x_min,x_max,300), np.linspace(y_min,y_max,300))
grid = np.c_[xx.ravel(), yy.ravel()]
Z = knn_pca.predict(grid).reshape(xx.shape)

plt.figure(figsize=(8,6))
plt.contourf(xx, yy, Z, alpha=0.6)
plt.scatter(X_pca[:,0], X_pca[:,1], c=y, edgecolor='k', s=40)
plt.xlabel('PCA1')
plt.ylabel('PCA2')
plt.title('Decision surface in PCA space (K=5)')
plt.show()

from sklearn.model_selection import cross_val_score

k_list = range(1,31)
cv_mean = []
for k in k_list:
    knn_cv = KNeighborsClassifier(n_neighbors=k)
    scores = cross_val_score(knn_cv, X_scaled, y, cv=5, scoring='accuracy')
    cv_mean.append(scores.mean())

best_k = k_list[int(np.argmax(cv_mean))]
print("Best K by CV:", best_k, "with accuracy:", max(cv_mean))
