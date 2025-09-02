import numpy as np
import pandas as pd
from nn_algorithm import CNN



def one_hot_encode(y, num_classes=10):
    return np.eye(num_classes)[y.reshape(-1)]

train_dataset = pd.read_csv('train.csv')
X = train_dataset.iloc[:, 1:].values
y = train_dataset.iloc[:, 0].values.reshape(-1, 1)


from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 0)

from sklearn.preprocessing import StandardScaler
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)
print(y_train)


nn = CNN(3, [784, 30, 10])
nn.ann(X_train, y_train)


y_preds = [nn.feedforward(x.reshape(-1,1)) for x in X_test]


y_column = np.vstack(y_preds)
import matplotlib.pyplot as plt


idx = 0  
digit = X_test[idx].reshape(28, 28)  

plt.imshow(digit, cmap='gray')       
plt.title(f"Label: {y_test[idx]}")
plt.axis('off')                       
plt.show()
print(nn.feedforward(X_test[idx].reshape(-1, 1)))

print(np.concatenate((y_column, y_test.reshape(len(y_test),1)),1))

from sklearn.metrics import confusion_matrix, accuracy_score
cm = confusion_matrix(y_test, y_column)
print(cm)
print(accuracy_score(y_test, y_column))




