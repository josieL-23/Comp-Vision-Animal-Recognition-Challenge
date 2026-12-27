import torch
import torch.nn as nn

class VGG11Style(nn.Module):

    def __init__(self, num_classes: int = 21):
        super().__init__()

        # layer 1
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(32)

        # layer 2
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        # layer 3
        self.conv3 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(128)

        # layer 4
        self.conv4 = nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, stride=1, padding=1)
        self.bn4 = nn.BatchNorm2d(128)

        # layer 5
        self.conv5 = nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3, stride=1, padding=1)
        self.bn5 = nn.BatchNorm2d(256)

        # layer 6
        self.conv6 = nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3, stride=1, padding=1)
        self.bn6 = nn.BatchNorm2d(256)

        # layer 7
        self.conv7 = nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3, stride=1, padding=1)
        self.bn7 = nn.BatchNorm2d(256)

        # layer 8
        self.conv8 = nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3, stride=1, padding=1)
        self.bn8 = nn.BatchNorm2d(256)

        self.relu = nn.ReLU()
        self.maxpool = nn.MaxPool2d(kernel_size=2)
        self.glavg = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(256, num_classes)  # computes one score per class
    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))   # layer 1 + maxpool
        x = self.maxpool(self.relu(self.bn2(self.conv2(x))))   # layer 2 + maxpool
        x = self.relu(self.bn3(self.conv3(x)))                 # layer 3
        x = self.maxpool(self.relu(self.bn4(self.conv4(x))))   # layer 4 + maxpool
        x = self.relu(self.bn5(self.conv5(x)))                 # layer 5
        x = self.maxpool(self.relu(self.bn6(self.conv6(x))))   # layer 6 + maxpool
        x = self.relu(self.bn7(self.conv7(x)))                 # layer 7
        x = self.maxpool(self.relu(self.bn8(self.conv8(x))))   # layer 8 + maxpool
        x = self.glavg(x)
        x = torch.flatten(x, 1)  # reshape 4D -> 2D 
        return self.fc(x)
