"""
This code trains Candidate Architecture 3: ResNet-18 Style CNN
using labelled images. 
"""

from cnn3 import Cnn3 

resNet = Cnn3()

# Training is repeated for X epochs and Y batches 
for images, labels in train_loader: # to do: define what OUR train_loader is
    # Step 1: pass training images into resNet model
    predictions = resNet(images)     

    # Step 2: calculate dissimilarity between true labels and prediction
    loss = loss_function(predictions, labels)   

    # Step 3: Clear gradient from Step 2
    optimizer.zero_grad()

    # Step 4: Calculate gradient with backpropagation 
    loss.backward()

    # Step 5: Update training weights
    optimizer.step()
