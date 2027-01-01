"""
This code trains Candidate Architecture 3, a ResNet-18 Style CNN,
using labelled images. 
"""

import torch.nn as nn
from project.resnet18_style import Cnn3 

resNet = Cnn3()

# Training is repeated for X epochs and Y batches 
for images, labels in trainingDataSet:
    # Step #: Clear gradient from Step #
    optimizer.zero_grad()

    # Step #: pass training images into resNet CNN model
    predictions = resNet(images)     

    # Step #: calculate loss(dissimilarity between true labels and prediction)
    loss = loss_function(predictions, labels)   

    # Step #: Calculate gradient through backpropagation 
    loss.backward()

    # Step #: Use calculated gradients to update training weights
    optimizer.step()
