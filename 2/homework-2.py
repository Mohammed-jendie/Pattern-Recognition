import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from skimage.measure import label, regionprops

MIN_AREA = 100   # ignore dust specks smaller than this
TOP_N    = 3     # how many brightest coins to keep

# 1) Load grayscale and threshold into a mask (True = bright = coin)
gray = np.array(Image.open('coins.png').convert('L'))
mask = gray >= 128

# 2) Label each blob and measure how bright it is on average
labels = label(mask)
coins  = [p for p in regionprops(labels, intensity_image=gray)
          if p.area >= MIN_AREA]
coins.sort(key=lambda p: p.intensity_mean, reverse=True) #this will sort them from brightest to darkest

top = coins[:TOP_N]       # top[0] is the brightest
#[:number] : will give all columns for row 0,1,...numbers
top_labels = [p.label for p in top]

# 3) Show only those coins: keep their pixels, zero everything else
shown = np.where(np.isin(labels, top_labels), gray, 0)

# 4) Draw
plt.figure(figsize=(8, 8))
plt.imshow(shown, cmap='gray')
plt.axis('off')

for rank, coin in enumerate(top):
    brightest = rank == 0
    plt.contour(labels == coin.label, [0.5],
                colors='yellow' if brightest else 'cyan',
                linewidths=2.5 if brightest else 1)

best   = top[0]
cy, cx = best.centroid                        # centroid is (row, col)
plt.text(cx + 30, cy, f"Avg: {best.intensity_mean:.1f}",
         color='red', fontsize=14, fontweight='bold')

plt.show()