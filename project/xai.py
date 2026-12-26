import numpy as np
import matplotlib.pyplot as plt
import torch
from PIL import Image
from captum.attr import Occlusion
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

# TODO import  preprocessing.py


def predict(model,image):
        model.eval() # using the fixed paparemeter while training 
        with torch.no_grad():
                prediction = model(image)
        return  prediction.argmax(dim=1).item() 

def grad_cam (model,image,last_layer,class_idx):  # needs class index and last layer of teh cnn  to evaluate the decision
        model.eval()
        cam = GradCAM(model=model, target_layers=[last_layer])
        target_class = [ClassifierOutputTarget(class_idx)] # craetes an obejtc with it gradcam gets the score the model  predicted for that calss_idx
        heatmap= cam(input_tensor= image, targets=target_class)
        return heatmap [0]

def show(image, cam_heatmap, class_idx): 
    height, width = cam_heatmap.shape      
    image = image.resize((width, height))  # resize image to same size as the heatmap ( for clarity)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].imshow(image)
    heatmap_plot = axes[1].imshow(cam_heatmap, cmap="jet")
    fig.colorbar(heatmap_plot, ax=axes[1])
    axes[1].set_title(f"Grad-CAM (class {class_idx})")
    plt.colorbar()
    for ax in axes:
        ax.axis("off")
    plt.show()

def explain(model, image, last_layer, class_idx=None):   # call this function from any other file to explain results 
      """image: PIL image, transform: eval transform from preprocessing.py,
      class_idx: class to explain (None = predicted class)."""
      x = transform(image)  # need preprocessing.py for this
      if class_idx is None:   # use teh predicted label if no class index is passed to the function
          class_idx = predict(model, x)
      heatmap = grad_cam(model, x, last_layer, class_idx)
      show(image, heatmap, class_idx)
      return heatmap