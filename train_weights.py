#!/usr/bin/env python3
"""
Train a 784→64→32→10 neural network on MNIST and export weights as JSON.
Uses pure numpy. Downloads MNIST from the internet if needed.
"""

import numpy as np
import json
import gzip
import os
import urllib.request
import struct

# --- MNIST download helpers ---
MNIST_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}

def download_mnist(data_dir="mnist_data"):
    os.makedirs(data_dir, exist_ok=True)
    for name, filename in FILES.items():
        path = os.path.join(data_dir, filename)
        if not os.path.exists(path):
            print(f"Downloading {filename}...")
            urllib.request.urlretrieve(MNIST_URL + filename, path)
    return data_dir

def load_images(path):
    with gzip.open(path, 'rb') as f:
        magic, num, rows, cols = struct.unpack('>IIII', f.read(16))
        data = np.frombuffer(f.read(), dtype=np.uint8)
        return data.reshape(num, rows * cols).astype(np.float32) / 255.0

def load_labels(path):
    with gzip.open(path, 'rb') as f:
        magic, num = struct.unpack('>II', f.read(8))
        return np.frombuffer(f.read(), dtype=np.uint8)

# --- Neural network ---
def relu(x):
    return np.maximum(0, x)

def relu_deriv(x):
    return (x > 0).astype(np.float32)

def softmax(x):
    ex = np.exp(x - np.max(x, axis=1, keepdims=True))
    return ex / np.sum(ex, axis=1, keepdims=True)

def cross_entropy_loss(probs, labels):
    n = probs.shape[0]
    log_probs = -np.log(probs[np.arange(n), labels] + 1e-8)
    return np.mean(log_probs)

def one_hot(labels, n_classes=10):
    n = labels.shape[0]
    oh = np.zeros((n, n_classes), dtype=np.float32)
    oh[np.arange(n), labels] = 1
    return oh

class Network:
    def __init__(self):
        # He initialization
        self.w1 = np.random.randn(784, 64).astype(np.float32) * np.sqrt(2.0 / 784)
        self.b1 = np.zeros(64, dtype=np.float32)
        self.w2 = np.random.randn(64, 32).astype(np.float32) * np.sqrt(2.0 / 64)
        self.b2 = np.zeros(32, dtype=np.float32)
        self.w3 = np.random.randn(32, 10).astype(np.float32) * np.sqrt(2.0 / 32)
        self.b3 = np.zeros(10, dtype=np.float32)

    def forward(self, x):
        self.x = x
        self.z1 = x @ self.w1 + self.b1
        self.a1 = relu(self.z1)
        self.z2 = self.a1 @ self.w2 + self.b2
        self.a2 = relu(self.z2)
        self.z3 = self.a2 @ self.w3 + self.b3
        self.a3 = softmax(self.z3)
        return self.a3

    def backward(self, labels, lr):
        n = self.x.shape[0]
        y = one_hot(labels)

        # Output layer gradient
        dz3 = (self.a3 - y) / n
        dw3 = self.a2.T @ dz3
        db3 = np.sum(dz3, axis=0)

        # Hidden layer 2
        da2 = dz3 @ self.w3.T
        dz2 = da2 * relu_deriv(self.z2)
        dw2 = self.a1.T @ dz2
        db2 = np.sum(dz2, axis=0)

        # Hidden layer 1
        da1 = dz2 @ self.w2.T
        dz1 = da1 * relu_deriv(self.z1)
        dw1 = self.x.T @ dz1
        db1 = np.sum(dz1, axis=0)

        # Update
        self.w3 -= lr * dw3
        self.b3 -= lr * db3
        self.w2 -= lr * dw2
        self.b2 -= lr * db2
        self.w1 -= lr * dw1
        self.b1 -= lr * db1

    def predict(self, x):
        return np.argmax(self.forward(x), axis=1)

def train():
    data_dir = download_mnist()

    print("Loading MNIST...")
    train_images = load_images(os.path.join(data_dir, FILES["train_images"]))
    train_labels = load_labels(os.path.join(data_dir, FILES["train_labels"]))
    test_images = load_images(os.path.join(data_dir, FILES["test_images"]))
    test_labels = load_labels(os.path.join(data_dir, FILES["test_labels"]))

    print(f"Train: {train_images.shape[0]} images, Test: {test_images.shape[0]} images")

    net = Network()
    batch_size = 128
    lr = 0.1
    epochs = 20

    for epoch in range(epochs):
        # Shuffle
        perm = np.random.permutation(train_images.shape[0])
        train_images = train_images[perm]
        train_labels = train_labels[perm]

        # Decay learning rate
        if epoch >= 10:
            current_lr = lr * 0.5
        elif epoch >= 15:
            current_lr = lr * 0.25
        else:
            current_lr = lr

        total_loss = 0
        n_batches = 0
        for i in range(0, train_images.shape[0], batch_size):
            xb = train_images[i:i+batch_size]
            yb = train_labels[i:i+batch_size]

            probs = net.forward(xb)
            loss = cross_entropy_loss(probs, yb)
            total_loss += loss
            n_batches += 1

            net.backward(yb, current_lr)

        # Evaluate
        test_preds = net.predict(test_images)
        accuracy = np.mean(test_preds == test_labels) * 100
        avg_loss = total_loss / n_batches
        print(f"Epoch {epoch+1:2d}/{epochs}: loss={avg_loss:.4f}, test_acc={accuracy:.2f}%")

    # Final accuracy
    test_preds = net.predict(test_images)
    final_acc = np.mean(test_preds == test_labels) * 100
    print(f"\nFinal test accuracy: {final_acc:.2f}%")

    # Export weights as JSON
    weights = {
        "w1": np.round(net.w1, 4).tolist(),
        "b1": np.round(net.b1, 4).tolist(),
        "w2": np.round(net.w2, 4).tolist(),
        "b2": np.round(net.b2, 4).tolist(),
        "w3": np.round(net.w3, 4).tolist(),
        "b3": np.round(net.b3, 4).tolist(),
    }

    json_str = json.dumps(weights, separators=(',', ':'))
    output_path = "mnist_weights.json"
    with open(output_path, 'w') as f:
        f.write(json_str)

    size_kb = os.path.getsize(output_path) / 1024
    print(f"\nWeights saved to {output_path} ({size_kb:.1f} KB)")
    print(f"Architecture: 784→64→32→10")

    return weights

if __name__ == "__main__":
    train()
