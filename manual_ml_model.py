import os
import cv2
import numpy as np
import time
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# Set dataset path
base_dir = "dataset"  # Replace with your actual dataset path
labels = os.listdir(base_dir)

# Feature & label storage
X = []
y = []

# Track image count
image_count = 0



# Extract features from images
for label in labels:
    folder_path = os.path.join(base_dir, label)
    for file in os.listdir(folder_path):
        image_path = os.path.join(folder_path, file)
        img = cv2.imread(image_path)
        if img is None:
            continue  # skip unreadable images

        img = cv2.resize(img, (128, 128))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Simple features: mean, std, histogram (16 bins)
        mean = np.mean(gray)
        std = np.std(gray)
        hist = cv2.calcHist([gray], [0], None, [16], [0, 256]).flatten()

        features = np.hstack([mean, std, hist])
        X.append(features)
        y.append(label)

        # Progress update
        image_count += 1
        if image_count % 500 == 0:
            print(f" Processed {image_count} images...")

print(f" Total images processed: {image_count}")

# Convert to arrays
X = np.array(X)
y = np.array(y)

# Split dataset into 80% train and 20% test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#  Train Logistic Regression
print("\n Training Logistic Regression...")
lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train, y_train)
print(" Logistic Regression training completed!")

#  Evaluate Logistic Regression
y_pred_lr = lr_model.predict(X_test)
lr_report = classification_report(y_test, y_pred_lr, output_dict=True)
print("\n📈 Logistic Regression Evaluation:")
print(classification_report(y_test, y_pred_lr))















# Save Logistic Regression model
os.makedirs("model", exist_ok=True)
joblib.dump(lr_model, "model/logistic_model.pkl")
print(" Logistic Regression model saved to 'model/logistic_model.pkl'")

# Save Logistic Regression metrics (classification report)
with open('model/lr_classification_report.txt', 'w') as f:
    f.write(str(lr_report))

# Save confusion matrix for Logistic Regression
conf_matrix_lr = confusion_matrix(y_test, y_pred_lr)
sns.heatmap(conf_matrix_lr, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix for Logistic Regression")
plt.savefig("model/conf_matrix_lr.png")
plt.clf()

#  Train Support Vector Machine (SVM)
print("\n Training SVM...")
svm_model = SVC(kernel='linear')  # You can also try 'rbf'
svm_model.fit(X_train, y_train)
print(" SVM training completed!")

#  Evaluate SVM
y_pred_svm = svm_model.predict(X_test)
svm_report = classification_report(y_test, y_pred_svm, output_dict=True)
print("\n SVM Evaluation:")
print(classification_report(y_test, y_pred_svm))

# Save SVM model
joblib.dump(svm_model, "model/svm_model.pkl")
print(" SVM model saved to 'model/svm_model.pkl'")

# Save SVM metrics (classification report)
with open('model/svm_classification_report.txt', 'w') as f:
    f.write(str(svm_report))

# Save confusion matrix for SVM
conf_matrix_svm = confusion_matrix(y_test, y_pred_svm)
sns.heatmap(conf_matrix_svm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix for SVM")
plt.savefig("model/conf_matrix_svm.png")
plt.clf()

# Optional: Plot and save accuracy/loss curves (if you want to track performance across epochs)
# This would typically be used if you're using a model like neural networks where you track performance during training.
# In this case, we don't have that, but you could track the accuracy if you're training models iteratively.

# Finished!
print("✅ Model training and evaluation completed!")



'''
psuedocode
1. define dataset path
2. for each image class:
    - read image
    -resize it to 128 x 128
    -convert to grayscale
    -extract features
        -mean = average pixel intensity
        -std = std of pixel values
        -hist = 16-bits grayscale histogram (normalized)

    -combine mean, std, hist = 18D feature vector
    -append feature to x and label to y

    convert to nmpy arrays and split the data

    -- one-Hot Encode Target Labels (for multiclass)
    -define list of all unique class labels
    - for each label in y:
        -create one-hot encoded row
    -result : y_train -> shape(N, num_classes)

    ------
    initialize the model parameters 
    -w : random small weights -> shape =(num_features, num_)classes)
    b : Zero bias -> shape = (1, num_classes)


    softmax and loss entopy
'''

'''import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split

#dataset path
base_dir = "dataset"
labels = sorted(os.listdir(base_dir))

#for feature vectors and labels

x=[]
y=[]

for label in labels:
    folder_path = os.path.join(base_dir, label)
    for file in os.listdir(folder_path):
        path=os.path.join(folder_path,file)
        img=cv2.imread(path)
        if img is None:
            continue
        img=cv2.resize(img, (128,128))
        gray=cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        mean=np.mean(gray)
        std=np.std(gray)
        hist=cv2.calcHist([gray], [0],None,[16], [0,256]).flatten()
        hist=hist/hist.sum() 

        features = np.hstack([mean,std,hist])
        x.append(features)
        y.append(label)

    x=np.array(x)
    y=np.array(y)

    #save label order for mapping later

class_labels =sorted(list(set(y)))

#train test split
X_train, X_test, Y_train, Y_test = train_test_split(x,y,test_size=0.2,random_state=42)


'''