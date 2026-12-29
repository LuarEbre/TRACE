import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import TransformerConv

HIDDEN_DIM = 32

class GNNTrajectoryPredictor(nn.Module):
    """Output per vehicle: 25 time steps x (dx, dy) in metres."""

    def __init__(self, in_features, hidden_dim=HIDDEN_DIM, future_steps=25, use_graph=True):
        super().__init__()
        self.future_steps = future_steps
        self.use_graph = use_graph      # False = baseline without neighbours

        # 1) process every vehicle on its own
        self.encoder = nn.Linear(in_features, HIDDEN_DIM)

        # 2) collect information from neighbours (4 edge values)
        self.conv1 = TransformerConv(HIDDEN_DIM, HIDDEN_DIM, edge_dim=4)
        self.conv2 = TransformerConv(HIDDEN_DIM, HIDDEN_DIM, edge_dim=4)

        # 3) prediction
        self.head = nn.Sequential(
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM),
            nn.ReLU(),
            nn.Linear(HIDDEN_DIM, future_steps * 2),
        )

        # start the last layer at zero: the untrained model equals constant velocity
        nn.init.zeros_(self.head[2].weight)
        nn.init.zeros_(self.head[2].bias)

    def forward(self, data):
        x = F.relu(self.encoder(data.x))

        if self.use_graph:
            x = x + F.relu(self.conv1(x, data.edge_index, data.edge_attr))
            x = x + F.relu(self.conv2(x, data.edge_index, data.edge_attr))

        out = self.head(x)
        return out.view(-1, self.future_steps, 2)
