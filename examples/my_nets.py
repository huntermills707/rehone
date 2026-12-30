"""The net of neural_net.py. It has to be in a file of its own."""

import torch
from torch import nn


class Net(nn.Module):
    def __init__(self, inputs, width=32):
        super().__init__()
        torch.manual_seed(0)  # the same start for every config
        self.layers = nn.Sequential(nn.Linear(inputs, width), nn.ReLU(),
                                    nn.Linear(width, 2),  # 2 classes
                                    nn.Softmax(dim=-1))

    def forward(self, X):
        return self.layers(X)
