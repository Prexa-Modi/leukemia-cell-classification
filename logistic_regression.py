import numpy as np

#softmax

def softmax(z):
    exp=np.exp(z - np.max(z, axis=1, keepdims=True))
    return exp / np.sum(exp, axis=1,keepdims=True)

def one_hot(y, class_list):
    onehot = np.zeros((len(y), len(class_list)))
    for i, label in enumerate(y):
        idx = class_list.index(label)
        onehot[i, idx] = 1
    return onehot

def train_logistic_regression(X, y, classes, lr=0.01, epochs=500):
    n_samples, n_features = X.shape
    n_classes = len(classes)

    W = np.random.randn(n_features, n_classes) * 0.01
    b = np.zeros((1, n_classes))

    y_encoded = one_hot(y, classes)

    for epoch in range(epochs):
        logits = np.dot(X, W) + b
        probs = softmax(logits)
        loss = cross_entropy(y_encoded, probs)

        # Gradients
        dW = (1/n_samples) * np.dot(X.T, (probs - y_encoded))
        db = (1/n_samples) * np.sum(probs - y_encoded, axis=0, keepdims=True)

        W -= lr * dW
        b -= lr * db

        if epoch % 100 == 0:
            print(f"Epoch {epoch}: Loss = {loss:.4f}")

    return W, b

def predict(X, W, b, classes):
    logits = np.dot(X, W) + b
    probs = softmax(logits)
    preds = np.argmax(probs, axis=1)
    return [classes[i] for i in preds]

from sklearn.metrics import classification_report
from manual_ml_model import X_train, X_test, y_train, y_test, class_labels

W, b = train_logistic_regression(X_train, y_train, class_labels, lr=0.01, epochs=500)

y_pred = predict(X_test, W, b, class_labels)

print("\n Classification Report:")
print(classification_report(y_test, y_pred))
