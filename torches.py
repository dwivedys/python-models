import torch

w = torch.tensor(24.0, requires_grad=True)
x = torch.tensor(3.0)
y = w * x

target = torch.tensor(10.0)

loss = (y - target)**2
print("loss = ", loss)
loss.backward()
print("gradient ", w.grad)