from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from torch_geometric.loader import DataLoader

DATASET_PATH = Path("data/training_data/highD")
criterion = nn.MSELoss()

ys = []
for pth in sorted(DATASET_PATH.glob("*.pth")):
    for data in torch.load(pth, weights_only=False):
        ys.append(data.y.float().reshape(-1))
mean_y = torch.cat(ys).mean()

# Dummy model always predicts mean value
losses = []
for pth in sorted(DATASET_PATH.glob("*.pth")):
    loader = DataLoader(torch.load(pth, weights_only=False), batch_size=16)
    for batch in loader:
        y = batch.y.float()
        pred = torch.full_like(y, mean_y)
        losses.append(criterion(pred, y).item())

dummy_loss = sum(losses) / len(losses)
print(f"Dummy MSE: {dummy_loss:.4f}")

# Writes to tensorboard
with SummaryWriter("runs/gnn/dummy") as writer:
    writer.add_scalar("Loss", dummy_loss, global_step=0)
