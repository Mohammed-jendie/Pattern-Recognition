# Import input/output utilities and image measurement tools from scikit-image
from skimage import io, measure

# Import Matplotlib's Pyplot module for rendering figures and images
import matplotlib.pyplot as plt

# Import Pandas for managing and formatting tabular data
import pandas as pd

# Load the image file 'toyobjects.png' from disk into a NumPy array 't'
t = io.imread('toyobjects.png')

# Modify the image background: replace all pixels with value 0 with 110
t[t==0] = 110

# Scan the image and assign a unique integer label to each connected component
l = measure.label(t)

# Shift the label values down by 1
l = l - 1

# Extract region properties (area, centroid, etc.) for each labeled object using 't' as intensity image
props = measure.regionprops(l, intensity_image=t)

# Create an 8x8 inch figure window for the grayscale image
plt.figure(figsize=(8,8))

# Display the image array 't' using a grayscale colormap
plt.imshow(t, cmap='gray')

# Set the title of the figure window to 'Orginal image'
plt.title('Orginal image')

# Hide the axis ticks and borders around the plot
plt.axis('off')

# Create a second 8x8 inch figure window
plt.figure(figsize = (8,8))

# Display the image array 't' using the 'cool' colormap
plt.imshow(t, cmap = 'cool')

# Hide the axis ticks and borders
plt.axis('off')

# Loop through each detected region to overlay its area text
for region in props :
    # Unpack the central y and x coordinates of the current region
    y, x = region.centroid
    
    # Place the calculated region area as black text at the object's center coordinates
    plt.text(x, y, f"{region.area}", color = 'black', fontsize = 12, ha = 'center')

# Set the title of this annotated plot to 'areas'
plt.title("areas")

# Count the total number of detected objects/regions
n = len(props)

# Initialize a wide 12x4 inch figure window for individual subplots
plt.figure(figsize = (12,4))

# Loop through each region with an index starting at 1
for i, region in enumerate(props, start = 1) :
    # Create a grid subplot slot (1 row, 4 columns, at position 'i')
    plt.subplot(1,4,i)
    
    # Display the binary cropped image of the individual object region
    plt.imshow(region.image)
    
    # Hide the axis ticks for the subplot
    plt.axis('off')
    
    # Set a title showing the object's label ID and its specific area
    plt.title(f"{region.label}\n Objects Area : {region.area}")

# Compile specified geometric properties into a Pandas DataFrame and set 'label' as the index
rp = pd.DataFrame(measure.regionprops_table(
    l, intensity_image=t,
    properties=['label', 'extent', 'area', 'perimeter', 'orientation', 'centroid'])).set_index('label')

# Print the complete DataFrame table formatted as a string to the console
print (rp.to_string())