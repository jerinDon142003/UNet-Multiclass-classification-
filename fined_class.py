import cv2
import numpy as np
import matplotlib.pyplot as plt


# lis = os.listdir("trainannot")
# ma = []
# for i in lis:
#     mask = cv2.imread("trainannot/" + i, 0)  # grayscale mask
#     ma.append(int(max(np.unique(mask))))

# print(max(ma))


mask = cv2.imread("trainannot/0016E5_08640.png", 0)  # grayscale mask

num_classes = 12

plt.figure(figsize=(15, 10))

for c in range(num_classes):

    class_mask = (mask == c).astype(np.uint8) * 255

    plt.subplot(3, 5, c + 1)
    plt.imshow(class_mask, cmap="gray")
    plt.title(f"Class {c}")
    plt.axis("off")

plt.show()


# Class ID	Object
# 0	Sky
# 1	Building
# 2	Pole
# 3	Road
# 4	Pavement / Sidewalk
# 5	Tree
# 6	Traffic Sign
# 7	Fence
# 8	Car
# 9	Pedestrian
# 10    Bicyclist
# 11	Road Marking
