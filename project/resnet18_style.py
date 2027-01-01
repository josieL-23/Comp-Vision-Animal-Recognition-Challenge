"""
This code implements Candidate Architecture 3, a ResNet-18 Style CNN. 

Important Convolutional Features:
- Residual Block 1 of Stages 2, 3, and 4 downsample using stride 2 & use a 
  projection shortcut 
- Residual Block 2 of Stages 1, 2, 4, and 4 uses stride 1, 
  uses an identity shortcut & doesn't downsample
"""

import torch
import torch.nn as nn

# ResNet18Style builds an untrained ResNet CNN with initial weights
class ResNet18Style(nn.Module):
    def __init__(self, num_of_classes=21):
        # initialises functionality inherity from nn.Module
        super().__init__()  

        ################## STEM LAYER: layer 1 
        self.stem_conv = nn.Conv2d(
            3, 32, kernel_size=3, stride=2, padding=1, bias=False
        )
        self.stem_bn = nn.BatchNorm2d(32)
        self.relu = nn.ReLU()
        self.maxpool = nn.MaxPool2d(
            kernel_size=3, stride=2, padding=1
        )

        ################## RESIDUAL STAGE 1: 32 Channels
        # Residual Block 1: layer 2 & layer 3
        self.stage1_block1 = ResidualBlock(32, 32, stride=1)
        # Residual Block 2: layer 4 & layer 5
        self.stage1_block2 = ResidualBlock(32, 32, stride=1)

        ################## RESIDUAL STAGE 2: 64 Channels
        # Residual Block 1: layer 6 & layer 7
        self.stage1_block1 = ResidualBlock(32, 64, stride=2)
        # Residual Block 2: layer 8 & layer 9
        self.stage1_block2 = ResidualBlock(64, 64, stride=1)

        ################## RESIDUAL STAGE 3: 128 Channels
        # Residual Block 1: layer 10 & layer 11
        self.stage1_block1 = ResidualBlock(64, 128, stride=2)
        # Residual Block 2: layer 12 & layer 13
        self.stage1_block2 = ResidualBlock(128, 128, stride=1)

        ################## RESIDUAL STAGE 4: 256 Channels
        # Residual Block 1: layer 14 & layer 15
        self.stage1_block1 = ResidualBlock(128, 256, stride=2)
        # Residual Block 2: layer 16 & layer 17
        self.stage1_block2 = ResidualBlock(256, 256, stride=1)

        # layer 18: Fully Connected Output Layer with 21 Outputs
        self.glavg = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(256, num_of_classes)
    def forward(self, x):
        ################## STEM LAYER
        x = self.stem_conv(x)
        x = self.stem_bn(x)
        x = self.relu(x)
        x = self.maxpool(x)

        ################## RESIDUAL STAGE 1
        x = self.stage1_block1(x)
        x = self.stage2_block2(x)

        ################## RESIDUAL STAGE 2
        x = self.stage1_block1(x)
        x = self.stage2_block2(x)

        ################## RESIDUAL STAGE 3
        x = self.stage1_block1(x)
        x = self.stage2_block2(x)

        ################## RESIDUAL STAGE 4
        x = self.stage1_block1(x)
        x = self.stage2_block2(x)

        # CLASSIFICATION
        x = self.glavg(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)

        return x

# ResidualBlock 
class ResidualBlock(nn.Module):
    def __init__(self, input, output, stride=1):
        super().__init__()
        # Convolutional layer 1
        self.conv1 = nn.Conv2d(
            input, 
            output, 
            kernel_size=3,
            stride=stride, 
            padding=1,
            bias=False
        )
        self.bn1 = nn.BatchNorm2d(output)
        # Convolutional layer 2
        self.conv2 == nn.Conv2d(
            output, 
            output, 
            kernel_size=3, 
            stride=1, 
            padding=1, 
            bias=False
        )
        self.bn2 = nn.BatchNorm2d(output)
        self.relu = nn.ReLU()
        self.shortcut = projection_shortcut(input, output, stride)
    # Performs the convolution of one residual block
    def forward(self, x):
        original = self.shortcut(x)

        # constructing the main path F(x)
        output = self.conv1(x)
        output = self.bn1(output)
        output = self.relu(output)
        output = self.conv2(output)
        output = self.bn2(output)

        # y = F(x) + x
        output = output + original

        # applying ReLU to y
        output = self.relu(output)

        return output
        
# Builds a projection shortcut layer based 
# on the no. of input feature maps and 
# no. of target output feature maps
def projection_shortcut(input, output, stride):
    if stride != 1 or input != output:
       # Case 1: dimensions differ
       conv = nn.Conv2d(in_channels = input,
                        out_channels=output, 
                        kernel_size=1, 
                        stride=stride, 
                        bias=False) 
       batch_norm = nn.BatchNorm2d(output)
       proj_shortcut = nn.Sequential(conv, batch_norm)
       return proj_shortcut
    else:
        # Case 2: dimensions match 
        return nn.Identity()