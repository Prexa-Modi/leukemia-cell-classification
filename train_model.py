#explore and display sample images
'''
1. for confirming the image folders are correctly used
2. bisualize a few images from each class
3. check image shapes, sizes, and colors
'''

'''
🎯 What We Did:
Opened each folder (basophil, myeloblast, etc.) inside the dataset/ directory.

Picked one sample image from each folder.

Displayed it using matplotlib.

✅ Why We Did This:
To make sure your folder structure is correct.

To visually confirm the images load properly.

To understand the size, type, and quality of your dataset.
'''

'''
import os
import matplotlib.pyplot as plt
#for image detection
import cv2

base_path = "dataset"
#list class folders
classes = os.listdir(base_path)
print("Classes found : ",classes)

#show 1 image per class
for label in classes:
    folder_path = os.path.join(base_path, label)
    image_name = os.listdir(folder_path)[0]
    image_path = os.path.join(folder_path, image_name)
    
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image,cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(2,2))
    plt.imshow(image)
    plt.title(label)
    plt.axis('off')
    plt.show()



'''


'''from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from prepare_data import train_data, val_data  # Get preprocessed data
# Step 1: Create the CNN model
model = Sequential()

# Step 2: Add convolution + pooling layers
model.add(Conv2D(32, (3, 3), activation='relu', input_shape=(128, 128, 3)))
model.add(MaxPooling2D(pool_size=(2, 2)))

model.add(Conv2D(64, (3, 3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))

# Step 3: Flatten the feature maps to feed into dense layers
model.add(Flatten())

# Step 4: Dense layer
model.add(Dense(128, activation='relu'))
model.add(Dropout(0.3))  # Helps prevent overfitting

# Step 5: Output layer — use number of classes
model.add(Dense(train_data.num_classes, activation='softmax'))

# Step 6: Compile the model
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Step 7: Show model summary
model.summary()
'''

from prepare_data import train_data, val_data
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import matplotlib.pyplot as plt
import os
import numpy as np

# Create the CNN model
model = Sequential()
model.add(Conv2D(32, (3, 3), activation='relu', input_shape=(128, 128, 3)))
model.add(MaxPooling2D(2, 2))
model.add(Conv2D(64, (3, 3), activation='relu'))
model.add(MaxPooling2D(2, 2))
model.add(Flatten())
model.add(Dense(128, activation='relu'))
model.add(Dropout(0.3))
model.add(Dense(train_data.num_classes, activation='softmax'))

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

model.summary()

# Setup callbacks
if not os.path.exists("model"):
    os.makedirs("model")

checkpoint = ModelCheckpoint("model/leukemia_model.h5", monitor='val_accuracy', save_best_only=True)
early_stop = EarlyStopping(monitor='val_loss', patience=3)

# Train the model
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=15,
    callbacks=[checkpoint, early_stop]
)

# Plot accuracy and loss
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label="Train Accuracy")
plt.plot(history.history['val_accuracy'], label="Validation Accuracy")
plt.title("Accuracy over Epochs")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label="Train Loss")
plt.plot(history.history['val_loss'], label="Validation Loss")
plt.title("Loss over Epochs")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()
plt.show()


# Predict on validation data
val_preds = model.predict(val_data)
y_pred = np.argmax(val_preds, axis=1)
y_true = val_data.classes
class_labels = list(val_data.class_indices.keys())

# Save evaluation report
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

report = classification_report(y_true, y_pred, target_names=class_labels)
with open("model/evaluation_report.txt", "w") as f:
    f.write(report)

print("Classification Report:")
print(report)

# Plot confusion matrix
conf_matrix = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8,6))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap="Blues", xticklabels=class_labels, yticklabels=class_labels)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()
