from read_matrix import load_matrix
import torch
import torch.nn as nn
import time

N, A, B = load_matrix("matrix.txt")

X = torch.tensor(A, dtype=torch.float32)
y = torch.tensor(B.sum(axis=1), dtype=torch.long) % 10   # fake label

model = nn.Sequential(
    nn.Linear(A.shape[1], 64),
    nn.ReLU(),
    nn.Linear(64, 10)
)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters())

start = time.time()
for epoch in range(50):
    optimizer.zero_grad()
    output = model(X)
    loss = criterion(output, y)
    loss.backward()
    optimizer.step()
end = time.time()

print("Neural Network time:", end-start)
