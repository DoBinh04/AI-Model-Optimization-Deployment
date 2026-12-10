"""CIFAR-10 loaders. Dùng chuẩn hoá ImageNet vì teacher là ResNet34 pretrained ImageNet;
student nhận cùng tensor đầu vào 32x32 (teacher tự upsample bên trong TeacherWrapper)."""
import torch
import torchvision
import torchvision.transforms as T

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_loaders(data_dir="./data", batch_size=128, num_workers=2, subset=None, seed=0):
    train_tf = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    test_tf = T.Compose([T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    train_set = torchvision.datasets.CIFAR10(data_dir, train=True, download=True, transform=train_tf)
    test_set = torchvision.datasets.CIFAR10(data_dir, train=False, download=True, transform=test_tf)
    if subset:
        train_set = torch.utils.data.Subset(train_set, list(range(subset)))
    g = torch.Generator()
    g.manual_seed(seed)
    pin = torch.cuda.is_available()
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=batch_size, shuffle=True, generator=g,
                                               num_workers=num_workers, pin_memory=pin, drop_last=True,
                                               persistent_workers=num_workers > 0)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=512, shuffle=False,
                                              num_workers=num_workers, pin_memory=pin)
    return train_loader, test_loader
