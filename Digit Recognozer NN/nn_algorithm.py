import numpy as np
from sklearn.metrics import accuracy_score

def one_hot_encode(y, num_classes=10):
    return np.eye(num_classes)[y.reshape(-1)]

class CNN:
    
    def __init__(self, learning_rate, sizes, epochs = 30, batch_size = 32):
        
        self.learning_rate = learning_rate
        self.layers = len(sizes)
        self.sizes = sizes
        self.biases = [np.random.randn(y, 1) for y in sizes[1:]]
        self.weights = [np.random.randn(y, x)
                        for x, y in zip(sizes[:-1], sizes[1:])]
        self.epochs = epochs
        self.batch_size = batch_size
       


    def feedforward(self, x):
        A = np.array(x).reshape(-1,1)
        for b, w in zip(self.biases, self.weights):
            z = w @ A + b
            A = self.sigmoid(z)
        return np.argmax(A)
    

    def ann(self, X, y):

        m, n = X.shape
        self.y = np.array(y)
        y = one_hot_encode(y, 10)
      
    
        for epoch in range(self.epochs):
            
            #mix up dataset for more stochastic process
            indicies = np.random.permutation(m)
            X_shuffle = X[indicies]
            y_shuffle = y[indicies]

            #make mini datasets that correspond to the batch size
            X_batch = [X_shuffle[i: i + self.batch_size] for i in range(0, m, self.batch_size)]
            y_batch = [y_shuffle[i: i + self.batch_size] for i in range(0, m, self.batch_size)]
            
            mini_batches = zip(X_batch, y_batch)

           
            for X_mini, y_mini in mini_batches:
                nabla_b = [np.zeros(b.shape) for b in self.biases]
                nabla_w = [np.zeros(w.shape) for w in self.weights]
                for x_sample, y_sample in zip(X_mini, y_mini):
                    y_sample = y_sample.reshape(-1,1)   
                    delta_n_b, delta_n_w = self.backprop(x_sample, y_sample)
                    nabla_w = [nw + dnw for nw, dnw in zip(nabla_w, delta_n_w)]
                    nabla_b = [nb + dnb for nb, dnb in zip(nabla_b, delta_n_b)]
                
                self.weights = [w - self.learning_rate * nw / self.batch_size for w, nw in zip(self.weights, nabla_w)]
                self.biases = [b - self.learning_rate * bw / self.batch_size for b, bw in zip(self.biases, nabla_b)]
            
            accuracy_score = self.evaluate(X)
            print(f'epoch {epoch + 1}/{self.epochs} \t accuracy:{accuracy_score * 100: .2f}')
    
    def evaluate(self, X):
        y_pred = [self.feedforward(x.reshape(-1,1)) for x in X]
        y_column = np.vstack(y_pred)
        return accuracy_score(self.y, y_column)
                
    def backprop(self, X, y):
        
        nabla_b = [np.zeros(b.shape) for b in self.biases]
        nabla_w = [np.zeros(w.shape) for w in self.weights]
        
        X = np.array(X).reshape(-1,1)
        activation = X
        activations = [X]

        z_values = []
        
        for b, w in zip(self.biases, self.weights):
            
            z = np.dot(w, activation) + b
            z_values.append(z)
            activation = self.sigmoid(z)
            activations.append(activation)
        
        output_err = self.cost_derivative(activations[-1], y) * self.sigmoid_prime(z_values[-1])
        nabla_b[-1] = output_err
        nabla_w[-1] = np.dot(output_err, activations[-2].transpose())

        for i in range(len(self.weights) - 2, -1, -1):
            z = z_values[i]
            sp = self.sigmoid_prime(z)
            output_err = np.dot(self.weights[i+1].T, output_err) * sp
            nabla_b[i] = output_err
            nabla_w[i] = np.dot(output_err, activations[i].T)

        return nabla_b, nabla_w


    def relu(self, z):

        #calculates a using activation function
        return np.maximum(0, z)

    def relu_derivative(self, z):
        return (z > 0).astype(float)

    def cost_derivative(self, y_hat, y):

        return y_hat - y

    def sigmoid(self, z):
        z = np.clip(z, -500, 500)  
        return 1.0/(1.0+np.exp(-z))
    
    def sigmoid_prime(self, z):
    
        return self.sigmoid(z)*(1-self.sigmoid(z))

