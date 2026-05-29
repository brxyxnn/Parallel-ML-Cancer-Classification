from mpi4py import MPI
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


rank = MPI.COMM_WORLD.rank
size = MPI.COMM_WORLD.size

data = pd.read_csv(r"C:\Users\btera\Downloads\Data11tumors.csv")


x = data.drop(['Classes'], axis=1)
y = data['Classes']

xTrain, xTest, yTrain, yTest = train_test_split(x, y, test_size=0.2, random_state=42)


if rank == 0:
    LRmodel = LogisticRegression(max_iter=1000)

    stTime = time.time()
    osSttime = os.times()
    LRmodel.fit(xTrain, yTrain)
    endTime = time.time()
    osEndtime = os.times()
    UserTime = osEndtime.user - osSttime.user
    totalTime = endTime - stTime

    yPredLR = LRmodel.predict(xTest)

    logisticRegAccuracyScore = accuracy_score(yTest, yPredLR) * 100
    print("Logistic Regression Accuracy: ", logisticRegAccuracyScore)
    print(f"User CPU Time: {UserTime}")
    print(f"System CPU Time: {totalTime}")

if rank == 1:
    DTmodel = DecisionTreeClassifier()

    stTime = time.time()
    osSttime = os.times()
    DTmodel.fit(xTrain, yTrain)
    endTime = time.time()
    osEndtime = os.times()
    UserTime = osEndtime.user - osSttime.user
    totalTime = endTime - stTime

    yPredDT = DTmodel.predict(xTest)

    DTAccuracyScore = accuracy_score(yTest, yPredDT) * 100
    print("Decision Tree Accuracy: ", DTAccuracyScore)
    print(f"User CPU Time: {UserTime}")
    print(f"System CPU Time: {totalTime}")

if rank == 2:
    SVMmodel = SVC(kernel='rbf')

    stTime = time.time()
    osSttime = os.times()
    SVMmodel.fit(xTrain, yTrain)
    endTime = time.time()
    osEndtime = os.times()
    UserTime = osEndtime.user - osSttime.user
    totalTime = endTime - stTime

    yPredSVM = SVMmodel.predict(xTest)

    SVMAccuracyScore = accuracy_score(yTest, yPredSVM) * 100
    print("SVM Accuracy: ", SVMAccuracyScore)
    print(f"User CPU Time: {UserTime}")
    print(f"System CPU Time: {totalTime}")

if rank == 3:
    RFmodel = RandomForestClassifier()

    stTime = time.time()
    osSttime = os.times()
    RFmodel.fit(xTrain, yTrain)
    endTime = time.time()
    osEndtime = os.times()
    UserTime = osEndtime.user - osSttime.user
    totalTime = endTime - stTime

    yPredRF = RFmodel.predict(xTest)

    RFAccuracyScore = accuracy_score(yTest, yPredRF) * 100
    print("Random Forest Accuracy: ", RFAccuracyScore)
    print(f"User CPU Time: {UserTime}")
    print(f"System CPU Time: {totalTime}")
