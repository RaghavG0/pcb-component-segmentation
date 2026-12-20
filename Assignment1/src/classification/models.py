import timm
import torch.nn as nn


def conv_bn(cin, cout, stride=1, groups=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, groups=groups, bias=False), nn.BatchNorm2d(cout), nn.SiLU(inplace=True))


class DWBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.dw = conv_bn(cin, cin, stride, groups=cin)
        self.pw = nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout), nn.SiLU(inplace=True))
        self.skip = stride == 1 and cin == cout

    def forward(self, x):
        y = self.pw(self.dw(x))
        return x + y if self.skip else y


class ScratchCNN(nn.Module):

    def __init__(self, num_classes=25):
        super().__init__()
        chans = [(32, 48, 2), (48, 48, 1), (48, 96, 2), (96, 96, 1), (96, 160, 2), (160, 160, 1), (160, 256, 2)]
        self.stem = conv_bn(3, 32, 2)
        self.blocks = nn.Sequential(*[DWBlock(a, b, s) for a, b, s in chans])
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(256, num_classes))

    def forward(self, x):
        return self.head(self.blocks(self.stem(x)))


def build_model(arch, num_classes=25, pretrained=False, freeze_backbone=False):
    if arch == "scratch_cnn":
        return ScratchCNN(num_classes)
    m = timm.create_model(arch, pretrained=pretrained, num_classes=num_classes, drop_rate=0.2)
    if freeze_backbone:
        for p in m.parameters():
            p.requires_grad = False
        keep = ["classifier", "conv_head", "norm_head", "bn2"]
        if freeze_backbone == "partial":
            n = len(m.blocks)
            keep += [f"blocks.{i}." for i in range(n - 2, n)]
        for name, p in m.named_parameters():
            if any(name.startswith(k) for k in keep):
                p.requires_grad = True
    return m


def count_params(m):
    return sum(p.numel() for p in m.parameters()), sum(p.numel() for p in m.parameters() if p.requires_grad)
