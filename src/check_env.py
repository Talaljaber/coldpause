"""Step 1 check: are all packages installed, and does a small GRU train here?

Run from the project folder:  .venv/Scripts/python.exe src/check_env.py
"""
import sys

import matplotlib
import numpy as np
import pandas as pd
import sklearn
import torch

print("python      ", sys.version.split()[0])
print("numpy       ", np.__version__)
print("pandas      ", pd.__version__)
print("scikit-learn", sklearn.__version__)
print("matplotlib  ", matplotlib.__version__)
print("torch       ", torch.__version__)
print("GPU visible ", torch.cuda.is_available())

# One training step on random numbers: 4 sequences, 10 pauses each, 8 inputs per pause.
torch.manual_seed(0)
x = torch.randn(4, 10, 8)
y = torch.randint(0, 2, (4, 10)).float()
gru = torch.nn.GRU(input_size=8, hidden_size=64, batch_first=True)
last_layer = torch.nn.Linear(64, 1)

hidden, _ = gru(x)
scores = last_layer(hidden)[..., 0]
loss = torch.nn.functional.binary_cross_entropy_with_logits(scores, y)
loss.backward()

assert scores.shape == (4, 10)
assert gru.weight_ih_l0.grad is not None
print("GRU training step OK")
