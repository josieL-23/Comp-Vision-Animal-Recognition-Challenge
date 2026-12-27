"""
This code implements Candidate Architecture 3, a ResNet-18 Style CNN. 
"""
import torch.nn as nn

# Cnn3 builds an untrained ResNet CNN with initial weights
class Cnn3(nn.Module):
    def __init__(self):
        # initialises functionality inherity from nn.Module
        super().__init__()  

        # creates convolutional layer part of the ResNet
        self.conv1 = nn.Conv2d(3, 32, 3)
        return self

    def forward(self, x):
        # TO DO 
        return x