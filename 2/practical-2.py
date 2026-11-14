import numpy as np
import matplotlib.pyplot as plt
from skimage import measure
from scipy import ndimage as ndi #used here for advanced morphological image operations (filling holes)
import PIL.Image as mg

img = mg.open('coins.png') # reading as image object
gray = np.array(img)
bw = img.convert('P') .convert('1') # pallate then black & white
        
mask = np.array(bw) #Turns the black-and-white PIL image into a NumPy boolean/binary array
plt.figure(figsize=(8,8))
plt.imshow(mask)
mask_filled = ndi.binary_fill_holes(mask)
plt.figure(figsize=(8,8))
plt.imshow(mask_filled)

contours = measure.find_contours(mask_filled.astype(float),level = 0.5)
L = measure.label(mask_filled)
plt.figure(figsize=(8,8))
plt.imshow(L) #In this plot, every coin will show up as a
# different color because they have different integer labels.

plt.figure(figsize=(8,8))
plt.imshow(gray,cmap='gray') # virdus
for i ,C in enumerate(contours,start = 1):
    r = C[:,0] #(the Y coordinates / rows)
    c = C[:,1]  #(the X coordinates / columns)
    #i will draw a green pixle for every point (c,r)
    plt.plot(c,r,color = 'g',linewidth = 5)
    plt.text(c[0],r[0],str(i),color='r', fontsize = 28)
plt.axis('off')
plt.title('coins.png Boundaries (green) and labels (red)')   

    
    
    
    
    
    
    
    
    
    
    