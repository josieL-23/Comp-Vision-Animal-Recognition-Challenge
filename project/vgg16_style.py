import torch
import torch.nn as nn


class VGG16Style(nn.Module):
    """Candidate 2: 13 convolutional layers in 5 groups (2, 2, 3, 3, 3), then one fully connected layer.

    Same idea as Candidate 1 (vgg11_style.py), but 5 layers deeper. The filters are half those of VGG-16.
    """

    def __init__(self, num_classes: int = 21):
        super().__init__()

        # layer 1
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(32)

        # layer 2
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(32)

        # layer 3
        self.conv3 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(64)

        # layer 4
        self.conv4 = nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.bn4 = nn.BatchNorm2d(64)

        # layer 5
        self.conv5 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, stride=1, padding=1)
        self.bn5 = nn.BatchNorm2d(128)

        # layer 6
        self.conv6 = nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, stride=1, padding=1)
        self.bn6 = nn.BatchNorm2d(128)

        # layer 7
        self.conv7 = nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, stride=1, padding=1)
        self.bn7 = nn.BatchNorm2d(128)

        # layer 8
        self.conv8 = nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3, stride=1, padding=1)
        self.bn8 = nn.BatchNorm2d(256)

        # layer 9
        self.conv9 = nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3, stride=1, padding=1)
        self.bn9 = nn.BatchNorm2d(256)

        # layer 10
        self.conv10 = nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3, stride=1, padding=1)
        self.bn10 = nn.BatchNorm2d(256)

        # layer 11
        self.conv11 = nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3, stride=1, padding=1)
        self.bn11 = nn.BatchNorm2d(256)

        # layer 12
        self.conv12 = nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3, stride=1, padding=1)
        self.bn12 = nn.BatchNorm2d(256)

        # layer 13
        self.conv13 = nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3, stride=1, padding=1)
        self.bn13 = nn.BatchNorm2d(256)

        self.relu = nn.ReLU()
        self.maxpool = nn.MaxPool2d(kernel_size=2)  # halves width and height
        self.glavg = nn.AdaptiveAvgPool2d(1)        # averages each feature map into one value
        self.fc = nn.Linear(256, num_classes)       # computes one score per class

    def forward(self, x):

        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(self.relu(self.bn2(self.conv2(x))))
       
        x = self.relu(self.bn3(self.conv3(x)))
        x = self.maxpool(self.relu(self.bn4(self.conv4(x))))
        
        x = self.relu(self.bn5(self.conv5(x)))
        x = self.relu(self.bn6(self.conv6(x)))
        x = self.maxpool(self.relu(self.bn7(self.conv7(x))))
       
        x = self.relu(self.bn8(self.conv8(x)))
        x = self.relu(self.bn9(self.conv9(x)))
        x = self.maxpool(self.relu(self.bn10(self.conv10(x))))
        
        x = self.relu(self.bn11(self.conv11(x)))
        x = self.relu(self.bn12(self.conv12(x)))
        x = self.maxpool(self.relu(self.bn13(self.conv13(x))))

        x = self.glavg(x)
        x = torch.flatten(x, 1)  # reshape 4D -> 2D
        return self.fc(x)        # no softmax here: CrossEntropyLoss already includes it