from torchvision.datasets import FashionMNIST
from torchvision.transforms import v2
import torch

transform = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])

train_set = FashionMNIST(root="data", train=True, download=True, transform=transform)
test_set = FashionMNIST(root="data", train=False, download=True, transform=transform)
