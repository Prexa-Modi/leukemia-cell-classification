from tensorflow.keras.preprocessing.image import ImageDataGenerator
import cv2
import matplotlib.pyplot as plt
import os



# Parameters
img_size = 128
batch_size = 32

# Create image data generator with normalization and validation split
datagen = ImageDataGenerator(
    rescale=1.0 / 255,       # Normalize images
    validation_split=0.2     # 80% train, 20% validation
)

# Load training data
train_data = datagen.flow_from_directory(
    directory="dataset",
    target_size=(img_size, img_size),
    batch_size=batch_size,
    class_mode='categorical',
    subset='training',
    shuffle=True
)

# Load validation data
val_data = datagen.flow_from_directory(
    directory="dataset",
    target_size=(img_size, img_size),
    batch_size=batch_size,
    class_mode='categorical',
    subset='validation',
    shuffle=True
)



# Pick one image from one class (e.g., myeloblast)
image_path = os.path.join("dataset", "myeloblast", os.listdir("dataset/myeloblast")[0])
original = cv2.imread(image_path)
original_rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)

# Convert to grayscale
gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)

# Apply Gaussian blur
blurred = cv2.GaussianBlur(gray, (5, 5), 0)

# Apply thresholding
_, thresholded = cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY)

# Apply edge detection
edges = cv2.Canny(blurred, threshold1=50, threshold2=150)

# Plot all images
plt.figure(figsize=(15, 8))

plt.subplot(2, 3, 1)
plt.imshow(original_rgb)
plt.title("1. Original")
plt.axis('off')

plt.subplot(2, 3, 2)
plt.imshow(gray, cmap='gray')
plt.title("2. Grayscale")
plt.axis('off')

plt.subplot(2, 3, 3)
plt.imshow(blurred, cmap='gray')
plt.title("3. Blurred")
plt.axis('off')

plt.subplot(2, 3, 4)
plt.imshow(thresholded, cmap='gray')
plt.title("4. Thresholded (Binary)")
plt.axis('off')

plt.subplot(2, 3, 5)
plt.imshow(edges, cmap='gray')
plt.title("5. Edge Detected")
plt.axis('off')

plt.tight_layout()
plt.show()
