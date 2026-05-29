from multiprocessing import Process, Queue
import pandas as pd
import numpy as np
import time
import os
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


def run_classifier(name, model, xTrain, xTest, yTrain, yTest, queue):
    stTime = time.time()
    osSttime = os.times()

    model.fit(xTrain, yTrain)

    endTime = time.time()
    osEndtime = os.times()

    userTime = osEndtime.user - osSttime.user
    wallTime = endTime - stTime

    yPred = model.predict(xTest)
    accuracy = accuracy_score(yTest, yPred) * 100

    queue.put((name, accuracy, userTime, wallTime))


if __name__ == "__main__":
    data = pd.read_csv(r"C:\Users\btera\OneDrive\Desktop\CS 4328 Final Project\Data11tumors.csv")

    x = data.drop(['Classes'], axis=1)
    y = data['Classes']

    xTrain, xTest, yTrain, yTest = train_test_split(x, y, test_size=0.2, random_state=42)

    queue = Queue()

    classifiers = [
        ("Logistic Regression", LogisticRegression(max_iter=1000)),
        ("Decision Tree",       DecisionTreeClassifier()),
        ("SVM",                 SVC(kernel='rbf')),
        ("Random Forest",       RandomForestClassifier()),
    ]

    processes = []
    for name, model in classifiers:
        p = Process(target=run_classifier, args=(name, model, xTrain, xTest, yTrain, yTest, queue))
        processes.append(p)
        p.start()

    for p in processes:
        p.join()

    results = [queue.get() for _ in processes]
    results.sort(key=lambda x: x[1], reverse=True)

    print(f"\n{'Classifier':<25} {'Accuracy':>10} {'User CPU':>12} {'Wall Time':>12}")
    print("-" * 62)
    for name, accuracy, userTime, wallTime in results:
        print(f"{name:<25} {accuracy:>9.2f}% {userTime:>11.3f}s {wallTime:>11.3f}s")