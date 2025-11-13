from read_matrix import load_matrix
import numpy as np
import time

N, A, B = load_matrix("matrix.txt")

# Use Matrix A as input features
X = A.astype(float)

# Use row sum of B as output (just for demonstration)
y = B.sum(axis=1)

# Add bias
X_b = np.c_[np.ones((N,1)), X]

theta = np.random.randn(X_b.shape[1])
learning_rate = 0.001
epochs = 200

start = time.time()
for epoch in range(epochs):
    prediction = X_b.dot(theta)               # uses SAME matrix A
    error = prediction - y
    gradient = (2/N) * X_b.T.dot(error)       # uses SAME matrix A
    theta -= learning_rate * gradient

end = time.time()

print("Linear Regression time:", end-start)
