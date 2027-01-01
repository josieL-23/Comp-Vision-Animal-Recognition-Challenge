import matplotlib.pyplot as plt
import torch
from captum.attr import Occlusion
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from preprocessing import eval_transform, square_crop

def predict(model,image):
        model.eval() # using the fixed paparemeter while training 
        with torch.no_grad():
                prediction = model(image)
        return  prediction.argmax(dim=1).item() 

def grad_cam (model,image,last_layer,class_idx):  # needs class index and last layer of teh cnn  to evaluate the decision
        model.eval() # uses fixed values it learned during training 
        cam = GradCAM(model=model, target_layers=[last_layer])
        target_class = [ClassifierOutputTarget(class_idx)] # craetes an obejtc with it gradcam gets the score the model  predicted for that calss_idx
        heatmap= cam(input_tensor= image, targets=target_class)
        return heatmap [0] # return the heatmap of teh frst image because we just passed one otherwise show will crash

def occlusion(model, image, class_idx): # tells me how much teh score of teh class drops depending on which part of teh image is hdden
    with torch.no_grad(): # 
        drop = Occlusion(model).attribute(
            image,
            target=class_idx,
            sliding_window_shapes=(3, 32, 32),  # the grey square: RGB, 32x32 pixels
            strides=(3, 16, 16),                #  move it 16 pixels each time
            baselines=0,                        # sqaure is grey=0
        )
    heatmap = drop[0, 0]      # take the heatmap of the first image
    heatmap[heatmap < 0] = 0  # neagtive values speak against the class so we set them to 0 
    heatmap =  (heatmap / (heatmap.max() + 1e-8)) # scale to 0..1, like Grad-CAM
    return heatmap.numpy()

def last_conv_layer(model):  # finds the last convolutional layer of the cnn, grad_cam needs it
    return [layer for layer in model.modules() if isinstance(layer, torch.nn.Conv2d)][-1]

def show(image,cam_heatmap,occ_heatmap,class_idx): 
    height, width = cam_heatmap.shape      
    image = image.resize((width, height))  # resize image to same size as the heatmap ( for clarity)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax in axes:
        ax.imshow(image)  # the photo is in all three pictures, the heatmaps are drawn on top of it
        ax.axis("off")
    axes[0].set_title(f"Image (class {class_idx})")
    axes[1].imshow(cam_heatmap, cmap="jet", vmin=0, vmax=1, alpha=0.5)  # alpha=0.5: half transparent
    axes[1].set_title(f"Grad-CAM (class {class_idx})")
    occ_heatmap_plot = axes[2].imshow(occ_heatmap, cmap="jet", vmin=0, vmax=1, alpha=0.5)
    axes[2].set_title(f"Occlusion Sensitivity (class {class_idx})")
    fig.colorbar(occ_heatmap_plot, ax=axes)  # one colour bar for all pictures, so they stay the same size
    plt.show()

def explain(model, image, class_idx=None):   # call this function from any other file to explain results 
      image = square_crop(image)  # same grey bars as the cnn sees, so the heatmap fits the image
      batch = eval_transform(image).unsqueeze(0)  # the cnn expects a batch, here with one image
      if class_idx is None:   # use teh predicted label if no class index is passed to the function
          class_idx = predict(model, batch)
      cam_heatmap = grad_cam(model, batch, last_conv_layer(model), class_idx)
      occ_heatmap = occlusion(model,batch,class_idx)
      show(image,cam_heatmap,occ_heatmap, class_idx)
      return cam_heatmap,occ_heatmap
