import torch
import torchvision.transforms as transforms
from PIL import Image
import rasterio
import numpy as np
import os
from models import GeneratorResNet
import matplotlib.pyplot as plt

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------
# Linear Stretch
# ---------------------------
def linear_stretch_255(band, lower_percent=2, upper_percent=98):
    valid_pixels = band[band >= 0]
    if len(valid_pixels) == 0:
        return np.zeros_like(band, dtype=np.uint8)
    min_val = np.percentile(valid_pixels, lower_percent)
    max_val = np.percentile(valid_pixels, upper_percent)
    stretched = np.clip(band, min_val, max_val)
    stretched = (stretched - min_val) / (max_val - min_val + 1e-8) * 255
    return stretched.astype(np.uint8)

# ---------------------------
# Load Model (supports arbitrary input size)
# ---------------------------
G_BA = GeneratorResNet(input_shape=(3, None, None), num_residual_blocks=9)
G_BA.load_state_dict(torch.load(
    "models/G_BA_98.pth",
    map_location=device
))
G_BA.to(device)
G_BA.eval()

# ---------------------------
# Read Remote Sensing Image (with geospatial coordinates)
# ---------------------------
image_B_path = "input/transfer_example/transfer_input_example.tif"
with rasterio.open(image_B_path) as src:
    image_B = src.read([1, 2, 3])
    transform_B = src.transform
    crs_B = src.crs
    H, W = src.height, src.width

# ---------------------------
# RGB Linear Stretching
# ---------------------------
r_stretched = linear_stretch_255(image_B[0])
g_stretched = linear_stretch_255(image_B[1])
b_stretched = linear_stretch_255(image_B[2])
image_B = np.stack([r_stretched, g_stretched, b_stretched], axis=-1)
print("✅ RGB bands stretched to 0-255")

# ---------------------------
# Create Mask (original negative-value regions)
# ---------------------------
with rasterio.open(image_B_path) as src:
    raw_B = src.read()
mask = np.all(raw_B < 0, axis=0).astype(np.float32)

# ---------------------------
# Preprocessing (no resizing)
# ---------------------------
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

image_B_tensor = transform(image_B).unsqueeze(0).to(device)
mask_tensor = torch.tensor(mask).unsqueeze(0).unsqueeze(0).to(device)
mask_tensor = mask_tensor.repeat(1, 3, 1, 1)

# ---------------------------
# Inference + Crop to original size (critical fix!)
# ---------------------------
with torch.no_grad():
    generated_image = G_BA(image_B_tensor)

# Critical fix: crop extra pixels to match original input size exactly
_, _, h_gen, w_gen = generated_image.shape
generated_image = generated_image[:, :, :H, :W]

# Now dimensions match, safe to multiply
generated_image = generated_image * (1 - mask_tensor)

# ---------------------------
# Post-processing
# ---------------------------
generated_image = generated_image.squeeze(0).cpu().detach().numpy()
generated_image = (generated_image + 1) / 2
generated_image = (generated_image * 255).astype('uint8')

# Display result
plt.imshow(generated_image.transpose(1, 2, 0))
plt.axis('off')
plt.show()

# ---------------------------
# Save output (preserve original size + coordinates)
# ---------------------------
output_dir = "output/transfer_example"
os.makedirs(output_dir, exist_ok=True)
image_B_name = os.path.splitext(os.path.basename(image_B_path))[0]
jpg_save_path = os.path.join(output_dir, f"{image_B_name}_transfered.jpg")
tif_save_path = os.path.join(output_dir, f"{image_B_name}_transfered.tif")

Image.fromarray(generated_image.transpose(1, 2, 0)).save(jpg_save_path, "JPEG")

with rasterio.open(
    tif_save_path, 'w',
    driver='GTiff',
    height=H, width=W, count=3, dtype='uint8',
    crs=crs_B, transform=transform_B
) as dst:
    dst.write(generated_image)

print(f"✅ Processing complete! Output size = Input size: {H} × {W}")
print(f"JPG saved to: {jpg_save_path}")
print(f"TIF saved to: {tif_save_path}")