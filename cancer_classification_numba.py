import pandas as pd
import numpy as np
import time
import os
from numba import njit, prange
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

@njit(parallel=True)
def normalize(X):
    result = np.empty_like(X)
    for i in prange(X.shape[1]):
        col = X[:, i]
        min_val = col.min()
        max_val = col.max()
        range_val = max_val - min_val
        if range_val == 0:
            result[:, i] = 0.0
        else:
            result[:, i] = (col - min_val) / range_val
    return result

data = pd.read_csv(r"C:\Users\btera\OneDrive\Desktop\CS 4328 Final Project\Data11tumors.csv")

x = data.drop(['Classes'], axis=1).values.astype(np.float64)
y = data['Classes'].values

print("Warming up Numba JIT compiler...")
normalize(x[:2])

print("Normalizing data with Numba...")
stTimeNumba = time.time()
xNormalized = normalize(x)
endTimeNumba = time.time()
print(f"Numba Normalization Time: {endTimeNumba - stTimeNumba:.3f}s")

xTrain, xTest, yTrain, yTest = train_test_split(xNormalized, y, test_size=0.2, random_state=42)

classifiers = [
    ("Logistic Regression", LogisticRegression(max_iter=1000)),
    ("Decision Tree",       DecisionTreeClassifier()),
    ("SVM",                 SVC(kernel='rbf')),
    ("Random Forest",       RandomForestClassifier()),
]

results = []
for name, model in classifiers:
    stTime = time.time()
    osSttime = os.times()

    model.fit(xTrain, yTrain)

    endTime = time.time()
    osEndtime = os.times()

    userTime = osEndtime.user - osSttime.user
    wallTime = endTime - stTime

    yPred = model.predict(xTest)
    accuracy = accuracy_score(yTest, yPred) * 100
    results.append((name, accuracy, userTime, wallTime))

results.sort(key=lambda x: x[1], reverse=True)

print(f"\n{'Classifier':<25} {'Accuracy':>10} {'User CPU':>12} {'Wall Time':>12}")
print("-" * 62)
for name, accuracy, userTime, wallTime in results:
    print(f"{name:<25} {accuracy:>9.2f}% {userTime:>11.3f}s {wallTime:>11.3f}s")