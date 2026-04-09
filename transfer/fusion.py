import os
import numpy as np
import rasterio

# Input image paths (relative path)
input_folder = r"input\fusion_example"
img1_path = os.path.join(input_folder, "fusion_input1.tif")
img2_path = os.path.join(input_folder, "fusion_input2.tif")

# Output folder path (relative path)
output_folder = r"output\fusion_example"
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

output_path = os.path.join(output_folder, "output_fusion.tif")

# Read image data (bands, height, width)
with rasterio.open(img1_path) as src1, rasterio.open(img2_path) as src2:
    data1 = src1.read()
    data2 = src2.read()

    bands, height1, width = data1.shape
    _, height2, _ = data2.shape

    # ===================== Core Modification: Vertical Fusion =====================
    # Overlap height: 128 pixels
    overlap_height = 128
    # Total merged height = height of img1 + height of img2 - overlapping region
    merged_height = height1 + height2 - overlap_height
    merged_width = width

    # Initialize merged data array
    merged_data = np.zeros((bands, merged_height, merged_width), dtype=np.float32)

    # Create vertical linear weight α: 0 → 1 from top to bottom
    # (weight of input2 decreases, weight of input1 increases)
    alpha = np.linspace(0.0, 1.0, overlap_height).reshape(-1, 1)
    alpha = np.repeat(alpha, merged_width, axis=1)  # shape: [overlap_height, width]

    # Fusion process for each band
    for b in range(bands):
        # 1. Upper non-overlapping region: use input2 completely
        merged_data[b, :height2 - overlap_height, :] = data2[b, :height2 - overlap_height, :]

        # 2. Middle overlapping region: vertical linear gradient fusion
        img2_overlap = data2[b, -overlap_height:, :]  # Bottom overlap region of input2
        img1_overlap = data1[b, :overlap_height, :]  # Top overlap region of input1
        blended = (1 - alpha) * img2_overlap + alpha * img1_overlap
        merged_data[b, height2 - overlap_height: height2, :] = blended

        # 3. Lower non-overlapping region: use input1 completely
        merged_data[b, height2:, :] = data1[b, overlap_height:, :]

    # Convert to uint8 and clip pixel values to valid range [0, 255]
    merged_data_uint8 = np.clip(merged_data, 0, 255).astype(np.uint8)

    # Write the fused result to output TIFF file
    with rasterio.open(
            output_path,
            'w',
            driver='GTiff',
            height=merged_height,
            width=merged_width,
            count=bands,
            dtype='uint8',
            crs=src1.crs,
            transform=src1.transform
    ) as dst:
        dst.write(merged_data_uint8)

print("Vertical gradient fusion completed! Output image path:", output_path)