import cv2
img = cv2.imread("data/test.jpg")
if img is None:
    print("Could not load image - check the path")
    exit()
print("Image shape:", img.shape)
cv2.imshow("My first image", img)
cv2.waitKey(0)
cv2.destroyAllWindows() 