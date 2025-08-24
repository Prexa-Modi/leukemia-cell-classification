'''from flask import Flask, render_template, request, redirect, url_for
import os

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/report/<model>')
def report(model):
    # Placeholder logic - dynamically load stats based on model type
    return render_template('report.html', model=model)

@app.route('/compare')
def compare():
    return render_template('compare.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Handle image upload + prediction logic here
    return redirect(url_for('index'))

@app.route('/pdf_report')
def pdf_report():
    # Generate and serve PDF report logic
    return "PDF generation coming soon!"

if __name__ == '__main__':
    app.run(debug=True)
'''

from flask import Flask, render_template, request, redirect, url_for
from tensorflow.keras.models import load_model
import joblib
import cv2
import numpy as np
import os
from werkzeug.utils import secure_filename
import numpy as np
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Define which classes are cancer-indicative
cancer_indicative_classes = ['myeloblast', 'erythroblast', 'monocyte']

# Optional: Add explanations for each cell type
cell_explanations = {
    "myeloblast": "Immature white blood cell. Often associated with leukemia.",
    "erythroblast": "Immature red blood cell, could indicate abnormal production.",
    "monocyte": "White blood cell involved in immune defense; abnormal levels may suggest issues.",
    "basophil": "White blood cell; can increase in allergies or blood disorders.",
    "seg_neutrophil": "Mature neutrophil; usually indicates normal immune function."
    # Add others if needed
}


app = Flask(__name__)

# Load CNN model
cnn_model = load_model("model/leukemia_model.h5")

# Load Manual models
lr_model = joblib.load("model/logistic_model.pkl")
svm_model = joblib.load("model/svm_model.pkl")

# Class labels (adjust based on your dataset)
class_labels = ['blast', 'myeloblast', 'promyelocyte', 'lymphocyte']  # update with actual classes

# Setup upload folder
UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
RESULT_FOLDER = 'static/results'


# Home route to display the upload form
'''@app.route('/')
def index():
    return render_template('index.html')
'''



def save_preprocessing_steps(image_path):
    os.makedirs("static/results", exist_ok=True)
    original = cv2.imread(image_path)
    if original is None:
        print("[ERROR] Image not found at:", image_path)
        return []

    original_rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresholded = cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY)
    edges = cv2.Canny(blurred, 50, 150)

    steps = [
        ("1_original.png", cv2.cvtColor(original_rgb, cv2.COLOR_RGB2BGR), "Original"),
        ("2_grayscale.png", gray, "Grayscale"),
        ("3_blurred.png", blurred, "Blurred"),
        ("4_thresholded.png", thresholded, "Thresholded (Binary)"),
        ("5_edges.png", edges, "Edge Detected")
    ]

    results_list = []
    for fname, img, label in steps:
        full_path = os.path.join("static/results", fname)
        cv2.imwrite(full_path, img)
        results_list.append((fname, label))

    return results_list




@app.route('/', methods=['GET', 'POST'])
def index():
    steps = []
    if request.method == 'POST':
        image = request.files.get('file')
        if image and image.filename != '':
            filename = secure_filename(image.filename)
            image_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
            image.save(image_path)
            steps = save_preprocessing_steps(image_path)

    return render_template('index.html', steps=steps)







# Route to handle the prediction
@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return "No image uploaded", 400

    file = request.files['image']
    if file.filename == '':
        return "No image selected", 400

    filename = secure_filename(file.filename)
    image_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(image_path)

    # Save preprocessing images
    steps = save_preprocessing_steps(image_path)

    model_type = request.form.get('model')
    web_image_path = f"/static/uploads/{filename}"

    # Get prediction
    if model_type == "cnn":
        result_data = predict_with_cnn(image_path)
    elif model_type in ["svm", "lr"]:
        result_data = predict_with_manual(image_path, method=model_type)
    else:
        result_data = {
        "result": "Invalid model selected",
        "label": "",
        "explanation": ""
        }

    return render_template("index.html", prediction=result_data, image_path=image_path)


# CNN Prediction function
from prepare_data import train_data


def predict_with_cnn(image_path):
    # Load image and preprocess
    img = load_img(image_path, target_size=(128, 128))
    img_array = img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Load model and predict
    model = load_model("model/leukemia_model.h5")
    pred = model.predict(img_array)

    # Get class label
    class_indices = {'basophil': 0, 'erythroblast': 1, 'monocyte': 2, 'myeloblast': 3, 'seg_neutrophil': 4}
    class_labels = [None] * len(class_indices)
    for label, index in class_indices.items():
        class_labels[index] = label

    predicted_label = class_labels[np.argmax(pred)]

    # Determine if it's cancer-indicative
    is_cancer = predicted_label in cancer_indicative_classes
    explanation = cell_explanations.get(predicted_label, "No explanation available.")

    # Create result string
    if is_cancer:
        result = f"🔴 Cancer-indicative cell detected: {predicted_label.capitalize()}"
    else:
        result = f"🟢 No cancer indicators detected: {predicted_label.capitalize()}"

    return {
        "label": predicted_label,
        "is_cancer": is_cancer,
        "result": result,
        "explanation": explanation
    }






# Manual ML Prediction (SVM or Logistic Regression)
def extract_manual_features(image_path):
    # Extract features from the image
    img = cv2.imread(image_path)
    img = cv2.resize(img, (128, 128))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mean = np.mean(gray)
    std = np.std(gray)
    hist = cv2.calcHist([gray], [0], None, [16], [0, 256]).flatten()
    return np.hstack([mean, std, hist])

'''def predict_with_manual(image_path):
    features = extract_manual_features(image_path).reshape(1, -1)
    
    # Choose SVM or Logistic Regression
    prediction_svm = svm_model.predict(features)[0]
    prediction_lr = lr_model.predict(features)[0]
    
    # Return either one based on which model is chosen
    # Here, we are returning SVM prediction, but you can switch between the two as needed
    return prediction_svm
'''

def predict_with_manual(image_path, method='svm'):
    features = extract_manual_features(image_path).reshape(1, -1)
    
    if method == 'lr':
        label = lr_model.predict(features)[0]
    else:
        label = svm_model.predict(features)[0]

    is_cancer = label in cancer_indicative_classes
    explanation = cell_explanations.get(label, "No explanation available.")

    result = f"🔴 Cancer-indicative cell detected: {label.capitalize()}" if is_cancer \
             else f"🟢 No cancer indicators detected: {label.capitalize()}"

    return {
        "label": label,
        "is_cancer": is_cancer,
        "result": result,
        "explanation": explanation
    }
    
def step_detail():
    filename = request.args.get('filename')
    if not filename:
        return "No image selected", 400

    # Now do your preprocessing magic here

    image_steps = [
        ("1_original.png", "Original"),
        ("2_grayscale.png", "Grayscale"),
        ("3_blurred.png", "Blurred"),
        ("4_thresholded.png", "Thresholded (Binary)"),
        ("5_edges.png", "Edge Detected")
    ]

    return render_template('step_detail.html', image_steps=image_steps)
    

def evaluate_model(model, X_test, y_test, model_type='CNN'):
    y_pred = model.predict(X_test)

    if model_type == 'manual':
        y_pred = y_pred.flatten()

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted', zero_division=1)
    recall = recall_score(y_test, y_pred, average='weighted', zero_division=1)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=1)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }

# Evaluate CNN Model
def evaluate_cnn(X_test, y_test):
    cnn_model = load_model("model/leukemia_model.h5")
    return evaluate_model(cnn_model, X_test, y_test, model_type='CNN')

# Evaluate Manual models (Logistic Regression, SVM)
def evaluate_manual(X_test, y_test):
    # Logistic Regression Evaluation
    lr_metrics = evaluate_model(lr_model, X_test, y_test, model_type='manual')

    # SVM Evaluation
    svm_metrics = evaluate_model(svm_model, X_test, y_test, model_type='manual')

    return {
        "lr_metrics": lr_metrics,
        "svm_metrics": svm_metrics
    }


# Run the app
if __name__ == '__main__':
    app.run(debug=True)
