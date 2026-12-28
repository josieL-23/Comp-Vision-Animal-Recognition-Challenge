"""
This code implements Candidate Architecture 3, a ResNet-18 Style CNN. 

Important Convolutional Features:
- Residual Block 1 of Stages 2, 3, and 4 downsample using stride 2 & use a 
  projection shortcut 
- Residual Block 2 of Stages 1, 2, 4, and 4 uses stride 1, 
  uses an identity shortcut & doesn't downsample
"""

import torch.nn as nn

# TO DO: projection shortcut for resizing after the y = F(x) + x 

# ResNet18Style builds an untrained ResNet CNN with initial weights
class ResNet18Style(nn.Module):
    def __init__(self):
        # initialises functionality inherity from nn.Module
        super().__init__()  

        # layer 1: STEM

        ################## RESIDUAL STAGE 1 
        # Residual Block 1 - 32 Channels
        # layer 2: 1.1 convolutional layer 1
        # layer 3: 1.1 convolutional layer 2
        # Residual Block 2
        # layer 4: 1.2 convolutional layer 1
        # layer 5: 1.2 convolutional layer 2

        ################## RESIDUAL STAGE 2
        # Residual Block 1 - 64 Channels
        # layer 6: 2.1 convolutional layer 1
        # layer 7: 2.1 convolutional layer 2
        # Residual Block 2
        # layer 8: 2.2 convolutional layer 1
        # layer 9: 2.2 convolutional layer 2

        ################## RESIDUAL STAGE 3
        # Residual Block 1 - 128 Channels 
        # layer 10: 3.1 convolutional layer 1
        # layer 11: 3.1 convolutional layer 2
        # Residual Block 2
        # layer 12: 3.2 convolutional layer 1
        # layer 13: 3.2 convolutional layer 2

        ################## RESIDUAL STAGE 4
        # Residual Block 1 - 256 Channels
        # layer 14: 4.1 convolutional layer 1
        # layer 15: 4.1 convolutional layer 2
        # Residual Block 2
        # layer 16: 4.2 convolutional layer 1
        # layer 17: 4.2 convolutional layer 2

        # layer 18: Fully Connected Output Layer
        # 21 Outputs

        # creates convolutional layer part of the ResNet
        self.conv1 = nn.Conv2d(3, 32, 3)
        return self

    def forward(self, x):
        # TO DO
        # also performs the addition of the shortcut layer 
        return x

# Builds a projection shortcut based on the number of input 
# feature maps and target output feature maps
def projection_shortcut(in_featuremaps, out_featuremaps, stride):
    if stride != 1 or in_featuremaps != out_featuremaps:
       conv = nn.Conv2d(in_channels=in_featuremaps, out_channels=out_featuremaps, 
                        kernel_size=1, stride=stride, bias=False) 
       batch_norm = nn.BatchNorm2d(out_featuremaps)
       proj_shortcut = nn.Sequential(conv, batch_norm)
       return proj_shortcut
    else:
        return nn.Identity()