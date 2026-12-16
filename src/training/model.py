"""model.py - ImageNet ResNet-50 with global average pooling, dropout and one linear layer."""
import torch
import torch.nn as nn
from torchvision import models


class LinearHead(nn.Module):
    def __init__(self, channels: int, n_classes: int, dropout: float):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(channels, n_classes)

    def forward(self, features):
        return self.fc(self.dropout(features))


class Classifier(nn.Module):
    """Input: one-channel slice in [0, 1]. Output: logits, and the pooled 2048-d features if return_features."""

    def __init__(self, n_classes: int = 3, dropout: float = 0.2, pretrained: bool = True):
        super().__init__()
        net = models.resnet50(weights="DEFAULT" if pretrained else None)
        self.features = nn.Sequential(*list(net.children())[:-2])
        self.head = LinearHead(2048, n_classes, dropout)
        self.register_buffer("mean", torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1))

    def forward(self, x, return_features: bool = False):
        fmap = self.features((x.expand(-1, 3, -1, -1) - self.mean) / self.std)
        logits = self.head(fmap.mean(dim=(2, 3)))
        return (logits, fmap.float().mean(dim=(2, 3))) if return_features else logits


def load_model(path) -> Classifier:
    """A trained model in evaluation mode on the GPU."""
    net = Classifier(pretrained=False)
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.cuda().eval().to(memory_format=torch.channels_last)


@torch.no_grad()
def predict(net, images, batch_size: int = 128):
    """Logits (float32) and features (float16) of uint8 images [N, H, W], given as a tensor on any device."""
    logits, feats = [], []
    for s in range(0, len(images), batch_size):
        x = images[s:s + batch_size].cuda().unsqueeze(1).float().div_(255.0)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o, f = net(x.contiguous(memory_format=torch.channels_last), return_features=True)
        logits.append(o.float().cpu())
        feats.append(f.half().cpu())
    return torch.cat(logits).numpy(), torch.cat(feats).numpy()
