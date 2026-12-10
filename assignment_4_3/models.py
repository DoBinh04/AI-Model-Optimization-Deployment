"""Teacher (ResNet34 pretrained ImageNet) và Student (CNN 3 lớp conv, ~1/10 số params)."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


def count_params(m: nn.Module):
    return sum(p.numel() for p in m.parameters())


# ----------------------------------------------------------------------------- teacher
class TeacherWrapper(nn.Module):
    """ResNet34 ImageNet-pretrained, thay fc -> 10 lớp.

    Ảnh CIFAR 32x32 quá nhỏ với stem của ResNet (stride tổng 32 -> feature 1x1), nên upsample lên
    `input_size` (mặc định 128) trước khi đưa vào: giữ được weight pretrained mà feature map còn 4x4 ở layer4.
    forward(return_features=True) trả thêm feature trung gian cho feature distillation.
    """

    def __init__(self, num_classes=10, pretrained=True, input_size=128):
        super().__init__()
        weights = torchvision.models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        self.net = torchvision.models.resnet34(weights=weights)
        self.net.fc = nn.Linear(self.net.fc.in_features, num_classes)
        self.input_size = input_size

    def forward(self, x, return_features=False):
        if x.shape[-1] != self.input_size:
            x = F.interpolate(x, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False)
        n = self.net
        x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
        f1 = n.layer1(x)
        f2 = n.layer2(f1)
        f3 = n.layer3(f2)
        f4 = n.layer4(f3)
        logits = n.fc(torch.flatten(n.avgpool(f4), 1))
        if return_features:
            return logits, {"layer2": f2, "layer3": f3, "layer4": f4}
        return logits


def load_teacher(path, device):
    ckpt = torch.load(path, map_location=device)
    t = TeacherWrapper(pretrained=False, input_size=ckpt.get("input_size", 128))
    t.load_state_dict(ckpt["model"])
    return t.to(device).eval()


# ----------------------------------------------------------------------------- student
class StudentCNN(nn.Module):
    """CNN 3 lớp conv: [conv3x3-BN-ReLU-MaxPool] x3 -> GAP -> Dropout -> FC.

    channels=(160, 320, 640) ~ 2.32M params  ≈ 1/9.2 ResNet34 (21.3M)  -> "~1/10".
    Shape với input 32x32: block1 160x16x16, block2 320x8x8, block3 640x4x4.
    """

    def __init__(self, num_classes=10, channels=(160, 320, 640), dropout=0.3):
        super().__init__()
        c1, c2, c3 = channels
        self.channels = channels

        def block(cin, cout):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout),
                                 nn.ReLU(inplace=True), nn.MaxPool2d(2))

        self.block1 = block(3, c1)
        self.block2 = block(c1, c2)
        self.block3 = block(c2, c3)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(c3, num_classes)

    def forward(self, x, return_features=False):
        f1 = self.block1(x)
        f2 = self.block2(f1)
        f3 = self.block3(f2)
        logits = self.fc(self.dropout(torch.flatten(F.adaptive_avg_pool2d(f3, 1), 1)))
        if return_features:
            return logits, {"block1": f1, "block2": f2, "block3": f3}
        return logits


# ----------------------------------------------------------------------------- feature distillation (bonus)
# cặp (feature student, feature teacher) được match. Với teacher input 128:
#   block2 (320x8x8)  <-> layer3 (256x8x8)
#   block3 (640x4x4)  <-> layer4 (512x4x4)
FEATURE_PAIRS = [("block2", "layer3"), ("block3", "layer4")]
TEACHER_CHANNELS = {"layer2": 128, "layer3": 256, "layer4": 512}


class FeatureAdapter(nn.Module):
    """Regressor 1x1 conv (FitNets) chiếu feature student sang số kênh của teacher.
    Chỉ dùng khi train, bỏ đi lúc inference -> không tính vào params của student."""

    def __init__(self, student_channels: dict, pairs=FEATURE_PAIRS):
        super().__init__()
        self.pairs = pairs
        self.adapters = nn.ModuleDict({
            s: nn.Sequential(nn.Conv2d(student_channels[s], TEACHER_CHANNELS[t], 1, bias=False),
                             nn.BatchNorm2d(TEACHER_CHANNELS[t]))
            for s, t in pairs
        })

    def forward(self, s_feats):
        return {s: self.adapters[s](s_feats[s]) for s, _ in self.pairs}


def student_feature_channels(student: StudentCNN):
    c1, c2, c3 = student.channels
    return {"block1": c1, "block2": c2, "block3": c3}


if __name__ == "__main__":
    t = TeacherWrapper(pretrained=False)
    s = StudentCNN()
    pt, ps = count_params(t), count_params(s)
    print(f"Teacher ResNet34: {pt / 1e6:.2f}M | Student: {ps / 1e6:.2f}M | ratio = 1/{pt / ps:.1f}")
    x = torch.randn(2, 3, 32, 32)
    _, tf = t(x, return_features=True)
    _, sf = s(x, return_features=True)
    print({k: tuple(v.shape) for k, v in tf.items()})
    print({k: tuple(v.shape) for k, v in sf.items()})
