import numpy as np

def load_matrix(filename):
    with open(filename, "r") as f:
        data = f.read().split()

    N = int(data[0])
    A = np.array(list(map(int, data[1:1+N*N]))).reshape(N, N)
    B = np.array(list(map(int, data[1+N*N:1+2*N*N]))).reshape(N, N)

    return N, A, B
