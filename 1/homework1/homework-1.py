from skimage import io, measure, color
import matplotlib.pyplot as plt
import numpy as np

img_rgb = io.imread('shapes4.png')
img_gray = color.rgb2gray(img_rgb)

binary = img_gray < 0.5

label_image = measure.label(binary)

props = measure.regionprops(label_image)

plt.figure(figsize=(6, 6))
plt.imshow(img_rgb)
plt.axis('off')

for region in props:
    area = region.area
    perimeter = region.perimeter
    extent = region.extent
    solidity = region.solidity
    
    if perimeter == 0:
        continue
        
    circularity = (4 * np.pi * area) / (perimeter ** 2)
    
    if circularity > 0.88:
        category = "Circle"
    elif extent > 0.90:
        category = "Square"
    elif solidity < 0.97:  # Heart has an indentation at the top
        category = "Heart"
    else:
        category = "Triangle"
        
    # Get the centroid (center coordinates) of the object
    y, x = region.centroid
    
    # 5. Write the category name in the center of the object on the image
    plt.text(x, y, category, color='red', fontsize=12, fontweight='bold', ha='center', va='center',
             bbox=dict(boxstyle='round,pad=0.2', fc='white', alpha=0.7))

plt.title("Classified Shapes", fontsize=14)
