import torch
import torch.nn as nn
from torchvision.models.video import R3D_18_Weights, r3d_18


class AnomalyDetection3DCNN(torch.nn.Module):
    """
    3D CNN based on ResNet-18 
    Detects anomalies from the perspective of the ego vehicle
    Uses the RGB-Camera's past 8 frames to infer whether there is currently an anomaly on screen
    An anomaly is defined as: static road objects (pylons / barriers / crashed cars) as well as pedestrians and cylcists
    at 256x128 (W x H) resolution -> input tensor shape: (B, 3, 8, 128, 256).
    """

    IN_CHANNELS = 3
    NUM_FRAMES = 8
    IMG_HEIGHT = 128
    IMG_WIDTH = 256

    def __init__(
        self,
        output_precision: int = 4,  # Decimal places for [0.0, 1.0] score at inference
        dropout: float = 0.2,
        pretrained: bool = True,
    ):
        super().__init__()
        self.output_precision = output_precision

        base = r3d_18(weights=R3D_18_Weights.DEFAULT if pretrained else None)

        # 3D ResNet-18 spatiotemporal backbone (native 3-channel RGB stem)
        self.stem = base.stem
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4

        # input = (B, 3, 8, 128, 256)

        # Batch
        # n-channels (Red, Green, Blue)
        # n-frames (past 8 frames)
        # height (128 pixels)
        # width (256 pixels)

        # for (B, 3, 8, 128, 256) input, layer4 outputs (B, 512, 1, 8, 16).
        # Fixed (1, 4, 4) pooling reduces spatial grid to (1, 2, 4) -> 4096 features.
        self.spatial_pool = nn.AvgPool3d(kernel_size=(1, 4, 4), stride=(1, 4, 4))
        feat_dim = 512 * 1 * 2 * 4  # 4096

        # Scalar binary classification head -> single logit per 8-frame clip
        self.head = nn.Sequential(
            nn.Linear(feat_dim, 512),
            nn.LayerNorm(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(512, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5 or x.shape[1:] != (
            self.IN_CHANNELS,
            self.NUM_FRAMES,
            self.IMG_HEIGHT,
            self.IMG_WIDTH,
        ):
            raise ValueError(
                f"Expected input shape (B, {self.IN_CHANNELS}, {self.NUM_FRAMES}, "
                f"{self.IMG_HEIGHT}, {self.IMG_WIDTH}), got {tuple(x.shape)}"
            )

        f = self.stem(x)
        f = self.layer1(f)
        f = self.layer2(f)
        f = self.layer3(f)
        f = self.layer4(f)

        f = self.spatial_pool(f).flatten(1)
        return self.head(f).squeeze(-1)  # raw logits in both train and eval

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        # returns [0.0, 1.0] probability estimate for the next 8 frames
        prob = torch.sigmoid(self.forward(x).float())
        return torch.round(prob, decimals=self.output_precision)