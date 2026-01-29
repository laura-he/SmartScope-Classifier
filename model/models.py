import torch
import torch.nn as nn
from torchvision.models import resnet50

class SimSiamEncoderClassifier(nn.Module):
    def __init__(
        self,
        encoder: nn.Module,
        feat_dim: int = 2048,
        n_classes: int = 4,
        freeze_encoder: bool = True,
    ):
        super().__init__()
        self.encoder = encoder
        self.model = nn.Sequential(
            nn.Linear(feat_dim, feat_dim),
            nn.ReLU(),
            nn.Linear(feat_dim, feat_dim),
            nn.ReLU(),
            nn.Linear(feat_dim, n_classes),
        )
        # self.head = nn.Linear(feat_dim, n_classes)

        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False

    def forward(self, x):
        z = self.encoder(x)   # [B, feat_dim]
        return self.model(z)


def build_simsiam_resnet_encoder(dim=2048):
    """
    Must EXACTLY match SimSiamResNet encoder definition.
    """
    base = resnet50(num_classes=dim, zero_init_residual=True)

    prev_dim = base.fc.weight.shape[1]

    base.fc = nn.Sequential(
        nn.Linear(prev_dim, prev_dim, bias=False),
        nn.BatchNorm1d(prev_dim),
        nn.ReLU(inplace=True),
        nn.Linear(prev_dim, prev_dim, bias=False),
        nn.BatchNorm1d(prev_dim),
        nn.ReLU(inplace=True),
        nn.Linear(prev_dim, dim, bias=True),
        nn.BatchNorm1d(dim, affine=False),
    )

    # SimSiam detail
    base.fc[6].bias.requires_grad = False

    return base

def load_simsiam_encoder_weights(encoder, ckpt_path):
    ckpt = torch.load(ckpt_path, map_location="cpu")

    # common patterns
    if "state_dict" in ckpt:
        sd = ckpt["state_dict"]
    else:
        sd = ckpt

    new_sd = {}
    for k, v in sd.items():
        if k.startswith("encoder."):
            new_sd[k[len("encoder."):]] = v
        elif not k.startswith("predictor"):
            new_sd[k] = v

    missing, unexpected = encoder.load_state_dict(new_sd, strict=False)
    print("missing:", missing)
    print("unexpected:", unexpected)

    return encoder