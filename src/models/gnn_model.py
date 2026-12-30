import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import TransformerConv

HIDDEN_DIM = 32

# Input:
# State of every vehicle [N, 6] = vx, vy, ax, ay, lentgh, width
# Edge index [2,E] = Matrix of Sender and Receiver
# Edge attr [E,4] = Attributes of every edge = delta(x), delta(y), delta(velocity x), delta(velocity y)

# Output:
# The deviation of the constant velocity from the actual speed => If the vehicle gets faster or slower after time
# pred [N, 25, 2] = Deviation of cv for every N vehicles, for 25 time steps, for length and width
class GNNTrajectoryPredictor(nn.Module):

    def __init__(self, in_features, hidden_dim=HIDDEN_DIM, future_steps=25, use_graph=True):
        super().__init__()
        self.future_steps = future_steps
        self.use_graph = use_graph

        # 1) process every vehicle on its own
        self.encoder = nn.Linear(in_features, hidden_dim)

        # 2) collect information from neighbours (4 edge values)
        self.conv1 = TransformerConv(hidden_dim, hidden_dim, edge_dim=4)
        self.conv2 = TransformerConv(hidden_dim, hidden_dim, edge_dim=4)

        # 3) prediction
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, HIDDEN_DIM),
            nn.ReLU(),
            nn.Linear(hidden_dim, future_steps * 2),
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
