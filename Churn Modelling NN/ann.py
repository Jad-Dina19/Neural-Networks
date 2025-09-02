import numpy as np
import pandas as pd
from ann_algorithm import ANN
dataset = pd.read_csv('Churn_Modelling.csv')
X = dataset.iloc[:, 3:-1].values
y = dataset.iloc[:, -1].values.reshape(-1, 1)

from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
X[:, 2] = le.fit_transform(X[:, 2])

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
ct = ColumnTransformer(transformers=[('encoder', OneHotEncoder(), [1])], remainder='passthrough')
X = np.array(ct.fit_transform(X))

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 0)

from sklearn.preprocessing import StandardScaler
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)
print(X_train.shape)

nn = ANN(0.5, [12, 12, 1])
nn.ann(X_train, y_train)
x = np.array(X_test[0]).reshape(-1,1)  

y_preds = [nn.feedforward(x.reshape(-1,1)) for x in X_test]
y_column = np.vstack(y_preds)   
print(np.concatenate((y_column, y_test.reshape(len(y_test),1)),1))

from sklearn.metrics import confusion_matrix, accuracy_score
cm = confusion_matrix(y_test, y_column)
print(cm)
print(accuracy_score(y_test, y_column))




