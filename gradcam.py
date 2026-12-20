"""
gradcam.py
----------
Explainable AI for the sonar classifier (Feature #5).

Draws a heatmap on top of a sonar image showing which regions the
ResNet18 model paid attention to when making its prediction.

USAGE (inside your existing notebook, after you've trained/loaded `model`):

    from gradcam import GradCAM, show_gradcam

    cam = GradCAM(model, target_layer=model.layer4[-1])
    show_gradcam(cam, image_path="path/to/test_image.jpg",
                 class_names=train_ds.classes, device=device)

This does NOT need any new data or retraining - it works directly on
your already-trained `best_model.pth`.
"""

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from torchvision import transforms

# Same normalization your training/val pipeline uses
_PREPROCESS = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])


class GradCAM:
    """
    Computes Grad-CAM heatmaps for a CNN classifier.

    target_layer: the last convolutional layer of the model.
    For torchvision's resnet18, this is `model.layer4[-1]`.
    """

    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None

        # Hooks capture the feature maps (forward) and their
        # gradients (backward) from the target layer.
        self.target_layer.register_forward_hook(self._save_activation)
        self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor, class_idx=None):
        """
        input_tensor: preprocessed image, shape (1, 3, 224, 224)
        class_idx: which class to explain. If None, uses the
                   model's own top prediction.
        Returns: (heatmap as 2D numpy array in [0,1], predicted class idx, probs)
        """
        self.model.eval()
        output = self.model(input_tensor)
        probs = F.softmax(output, dim=1)[0]

        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        self.model.zero_grad()
        # Backprop only the score for the class we want to explain
        score = output[0, class_idx]
        score.backward()

        # Global-average-pool the gradients -> importance weight per channel
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)  # (1, 1, H, W)
        cam = F.relu(cam)  # only keep features that positively support the class

        cam = cam.squeeze().cpu().numpy()
        if cam.max() > 0:
            cam = cam / cam.max()  # normalize 0-1

        return cam, class_idx, probs.detach().cpu().numpy()


def show_gradcam(cam_obj, image_path, class_names, device, save_path=None):
    """
    Runs Grad-CAM on one image and displays / saves a 3-panel figure:
    original image | heatmap | overlay.
    """
    img = Image.open(image_path).convert("RGB")
    input_tensor = _PREPROCESS(img).unsqueeze(0).to(device)

    heatmap, class_idx, probs = cam_obj.generate(input_tensor)

    # Resize heatmap to match the original image size
    heatmap_resized = np.array(Image.fromarray((heatmap * 255).astype(np.uint8))
                                .resize(img.size, resample=Image.BILINEAR)) / 255.0

    img_np = np.array(img.resize((224, 224))) / 255.0
    heatmap_224 = np.array(Image.fromarray((heatmap * 255).astype(np.uint8))
                            .resize((224, 224), resample=Image.BILINEAR)) / 255.0

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    axes[0].imshow(img_np)
    axes[0].set_title("Original")
    axes[0].axis("off")

    axes[1].imshow(heatmap_224, cmap="jet")
    axes[1].set_title("Grad-CAM Heatmap")
    axes[1].axis("off")

    axes[2].imshow(img_np)
    axes[2].imshow(heatmap_224, cmap="jet", alpha=0.45)
    axes[2].set_title("Overlay")
    axes[2].axis("off")

    pred_name = class_names[class_idx]
    confidence = probs[class_idx] * 100
    fig.suptitle(f"Prediction: {pred_name}  ({confidence:.1f}% confidence)")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()

    return pred_name, confidence
