import numpy as np

class LinearRegression:
    def __init__(self, learning_rate=0.01, iterations=10000):
        self.lr = learning_rate
        self.iterations = iterations
        self.weights = None
        self.bias = None
        self.history = []
        
    def fit(self, X, y):
        """
        Args:
            X: (n_samples, n_features)
            y: (n_samples, 1) 
        """
        n_samples, n_features = X.shape
        
        self.weights = np.zeros((n_features, 1))
        self.bias = 0
        
        for i in range(self.iterations):
            y_pred = np.dot(X, self.weights) + self.bias
            
            dw = (1 / n_samples) * np.dot(X.T, (y_pred - y))
            db = (1 / n_samples) * np.sum(y_pred - y)
            
            self.weights -= self.lr * dw
            self.bias -= self.lr * db
            
            cost = np.mean((y - y_pred) ** 2)
            self.history.append(cost)
            
            if i % 100 == 0:
                print(f'Iter {i}: Cost {cost:.4f}')
    
    def predict(self, X):
        return np.dot(X, self.weights) + self.bias