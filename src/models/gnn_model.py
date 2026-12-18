import torch
import torch.nn as nn
from torch_geometric.nn import GATv2Conv


class GNNVehiclePositionPredictor(nn.Module):
    def __init__(self, in_features: int, out_features: int = 2, hidden_dim: int = 64):
        super().__init__()

        # Normalisation & Projection on hidden_dim
        self.norm_in = nn.LayerNorm(in_features)
        self.proj = nn.Linear(in_features, hidden_dim)

        # Graph Attention Layers
        self.conv1 = GATv2Conv(hidden_dim, hidden_dim, heads=2, concat=False)
        self.norm1 = nn.LayerNorm(hidden_dim)

        self.conv2 = GATv2Conv(hidden_dim, hidden_dim, heads=1, concat=False)
        self.norm2 = nn.LayerNorm(hidden_dim)

        # Activation and Dropout
        self.act = nn.GELU()
        self.drop = nn.Dropout(p=0.1)

        # Main Sequence Block
        self.pos_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, out_features),
        )

    def forward(self, data, edge_index=None):
        if edge_index is None:
            x, edge_index = data.x, data.edge_index
        else:
            x = data

        if x.numel() == 0:
            return torch.empty(
                (0, self.pos_head[-1].out_features),
                dtype=x.dtype,
                device=x.device,
            )

        edge_index = edge_index.to(device=x.device, dtype=torch.long)

        y = self.act(self.proj(self.norm_in(x)))

        y = self.norm1(y + self.drop(self.act(self.conv1(y, edge_index))))

        y = self.norm2(y + self.drop(self.act(self.conv2(y, edge_index))))

        return self.pos_head(y)
