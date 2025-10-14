import torch
from torchvision import models, transforms
import requests
from io import BytesIO
from PIL import Image
import matplotlib.pyplot as plt
import cv2
import numpy as np

# -----------------------------
# Unsplash Dev Authentication
# -----------------------------

ACCESS_KEY = "YOUR_UNSPLASH_API_KEY"
NUM_IMAGES = 10

# -----------------------------
# Pretrained DeepLabV3 model
# -----------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
deeplab_model = models.segmentation.deeplabv3_resnet101(pretrained=True).eval().to(device)

# --- Preprocess for DeepLabV3 (no resizing) ---
preprocess_no_resize = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# -----------------------------
# Unsplash Dataset
# -----------------------------

response = requests.get(
    f"https://api.unsplash.com/photos/random?count={NUM_IMAGES}",
    headers={"Authorization": f"Client-ID {ACCESS_KEY}"}
).json()

images = []
for i, img_info in enumerate(response):
    url = img_info["urls"]["regular"]
    r = requests.get(url)
    img = Image.open(BytesIO(r.content)).convert("RGB")
    images.append({"id": f"image_{i}", "image": img})

# -----------------------------
# Mask / Focus Functions
# -----------------------------

def global_focus(image):
    gray = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY)
    score = round(float(min(1.0, cv2.Laplacian(gray, cv2.CV_64F).var() / 5000.0)), 2)
    lap_mask = cv2.Laplacian(gray, cv2.CV_64F)
    lap_mask = np.uint8(np.clip(lap_mask, 0, 255))
    return score, lap_mask

def saliency_mask(image):
    img_np = np.array(image)
    h, w = img_np.shape[:2]
    saliency = cv2.saliency.StaticSaliencySpectralResidual_create()
    success, sal_map = saliency.computeSaliency(img_np)
    if not success:
        return np.zeros((h, w), dtype=np.uint8)
    sal_map = (sal_map * 255).astype(np.uint8)
    sal_map = cv2.resize(sal_map, (w, h), interpolation=cv2.INTER_NEAREST)
    _, mask = cv2.threshold(sal_map, 128, 255, cv2.THRESH_BINARY)
    return mask

def canny_mask(image, low_thresh=50, high_thresh=150):
    gray = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, low_thresh, high_thresh)
    return edges

def deeplab_mask(image):
    img_np = np.array(image)
    h, w = img_np.shape[:2]
    input_tensor = preprocess_no_resize(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = deeplab_model(input_tensor)['out'][0]

    seg_mask = output.argmax(0).byte().cpu().numpy()
    binary_mask = np.where(seg_mask > 0, 255, 0).astype(np.uint8)

    # Resize to original if needed
    if binary_mask.shape != (h, w):
        binary_mask = cv2.resize(binary_mask, (w, h), interpolation=cv2.INTER_NEAREST)

    # Fallback if mask is empty
    if binary_mask.sum() == 0:
        binary_mask = np.ones((h, w), dtype=np.uint8) * 255  # full image mask

    return binary_mask

def masked_focus(image, mask):
    gray = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY)
    masked_gray = cv2.bitwise_and(gray, gray, mask=mask)
    score = round(float(min(1.0, cv2.Laplacian(masked_gray, cv2.CV_64F).var() / 5000.0)), 2)
    return score

# -----------------------------
# Run & Display
# -----------------------------
for img_data in images:
    img = img_data["image"]
    img_np = np.array(img)

    # Generate masks
    lap_score, lap_mask = global_focus(img)
    sal_mask = saliency_mask(img)
    can_mask = canny_mask(img)
    dl_mask = deeplab_mask(img)

    # Compute masked focus scores
    sal_score = masked_focus(img, sal_mask)
    can_score = masked_focus(img, can_mask)
    dl_score = masked_focus(img, dl_mask)

    # Plot original + masks side by side
    fig, axes = plt.subplots(1, 5, figsize=(25,5))
    axes[0].imshow(img_np)
    axes[0].set_title("Original")
    axes[0].axis("off")

    axes[1].imshow(img_np)
    axes[1].imshow(lap_mask, cmap='gray', alpha=0.5)
    axes[1].set_title(f"Laplacian Mask\nFocus: {lap_score}")
    axes[1].axis("off")

    axes[2].imshow(img_np)
    axes[2].imshow(sal_mask, cmap='hot', alpha=0.4)
    axes[2].set_title(f"Saliency Mask\nFocus: {sal_score}")
    axes[2].axis("off")

    axes[3].imshow(img_np)
    axes[3].imshow(can_mask, cmap='gray', alpha=0.5)
    axes[3].set_title(f"Canny Mask\nFocus: {can_score}")
    axes[3].axis("off")

    axes[4].imshow(img_np)
    axes[4].imshow(dl_mask, cmap='gray', alpha=0.4)
    axes[4].set_title(f"DeepLabV3 Mask\nFocus: {dl_score}")
    axes[4].axis("off")

    plt.show()