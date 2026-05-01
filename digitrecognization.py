# ----------------------------------------
# Import required libraries
# ----------------------------------------

import numpy as np   # Used for numerical operations (arrays, matrices, math)
from sklearn.datasets import load_digits   # Built-in digit dataset (8x8 images)
from sklearn.model_selection import train_test_split   # To split data into train/test
from sklearn.preprocessing import MinMaxScaler   # For normalization (scaling values)


# ----------------------------------------
# 1. Load dataset
# ----------------------------------------

# Load the digits dataset (each image is 8x8 pixels)
data = load_digits()

# data.images → actual pixel data (shape: number_of_samples × 8 × 8)
X = data.images  

# data.target → labels (digits 0–9)
y = data.target  


# ----------------------------------------
# 2. Resize images from 8x8 → 28x28
# ----------------------------------------

# Neural networks for digit recognition usually expect 28x28 input (like MNIST)
# So we artificially upscale 8x8 images to 28x28

def upscale_to_28x28(images):
    upscaled = []  # list to store resized images
    
    for img in images:
        # np.kron repeats each pixel into a 4x4 block
        # This increases size from 8x8 → 32x32
        img_large = np.kron(img, np.ones((4, 4)))
        
        # Crop the 32x32 image to 28x28 (standard input size)
        img_28 = img_large[:28, :28]
        
        upscaled.append(img_28)  # store result
    
    return np.array(upscaled)  # convert list to numpy array

# Apply resizing
X = upscale_to_28x28(X)


# ----------------------------------------
# Flatten images (2D → 1D)
# ----------------------------------------

# Neural networks expect input as a vector
# Convert 28x28 → 784 features per image
X = X.reshape(X.shape[0], -1)


# ----------------------------------------
# Normalize pixel values
# ----------------------------------------

# Scaling helps faster and more stable training
# Converts values into range [0,1]
scaler = MinMaxScaler()
X = scaler.fit_transform(X)


# ----------------------------------------
# Split dataset into training and testing
# ----------------------------------------

# 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)


# ----------------------------------------
# 3. One-hot encoding of labels
# ----------------------------------------

# Convert labels like 3 → [0,0,0,1,0,0,0,0,0,0]
# Needed for multi-class classification

def one_hot(y, num_classes=10):
    encoded = np.zeros((y.shape[0], num_classes))  # create zero matrix
    
    # Set correct class index to 1
    encoded[np.arange(y.shape[0]), y] = 1
    
    return encoded

# Encode labels
y_train_enc = one_hot(y_train)
y_test_enc = one_hot(y_test)


# ----------------------------------------
# 4. Initialize Neural Network parameters
# ----------------------------------------

# Input layer size (784 features = 28x28 pixels)
input_size = 784  

# Hidden layer neurons
hidden_size = 128  

# Output layer (10 digits: 0–9)
output_size = 10  

# Set random seed for reproducibility
np.random.seed(42)

# Initialize weights with small random values
W1 = np.random.randn(input_size, hidden_size) * 0.01
b1 = np.zeros((1, hidden_size))  # bias for hidden layer

W2 = np.random.randn(hidden_size, output_size) * 0.01
b2 = np.zeros((1, output_size))  # bias for output layer


# ----------------------------------------
# Activation functions
# ----------------------------------------

# ReLU: replaces negative values with 0
def relu(x):
    return np.maximum(0, x)

# Derivative of ReLU (used in backpropagation)
def relu_derivative(x):
    return x > 0

# Softmax: converts outputs into probabilities
def softmax(x):
    # Subtract max for numerical stability
    exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    
    # Normalize to sum = 1
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)


# ----------------------------------------
# 5. Training (Forward pass + Backpropagation)
# ----------------------------------------

learning_rate = 0.2   # step size for weight updates
epochs = 50           # number of training iterations

for epoch in range(epochs):

    # ---- Forward Pass ----
    
    # Input → Hidden layer
    Z1 = np.dot(X_train, W1) + b1   # linear combination
    A1 = relu(Z1)                  # apply activation
    
    # Hidden → Output layer
    Z2 = np.dot(A1, W2) + b2
    A2 = softmax(Z2)              # predicted probabilities


    # ---- Loss Calculation ----
    
    # Cross-entropy loss (measures prediction error)
    loss = -np.mean(np.sum(y_train_enc * np.log(A2 + 1e-8), axis=1))


    # ---- Backpropagation ----
    
    # Error at output layer
    dZ2 = A2 - y_train_enc
    
    # Gradients for weights and bias (output layer)
    dW2 = np.dot(A1.T, dZ2) / X_train.shape[0]
    db2 = np.mean(dZ2, axis=0, keepdims=True)
    
    # Backpropagate error to hidden layer
    dA1 = np.dot(dZ2, W2.T)
    dZ1 = dA1 * relu_derivative(Z1)
    
    # Gradients for hidden layer
    dW1 = np.dot(X_train.T, dZ1) / X_train.shape[0]
    db1 = np.mean(dZ1, axis=0, keepdims=True)


    # ---- Update weights ----
    
    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1
    
    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2


    # Print progress
    print(f"Epoch {epoch+1}/{epochs}, Loss: {loss:.4f}")


# ----------------------------------------
# 6. Testing (Model Evaluation)
# ----------------------------------------

# Forward pass on test data
Z1_test = np.dot(X_test, W1) + b1
A1_test = relu(Z1_test)

Z2_test = np.dot(A1_test, W2) + b2
A2_test = softmax(Z2_test)

# Get predicted class (highest probability)
predictions = np.argmax(A2_test, axis=1)

# Calculate accuracy
accuracy = np.mean(predictions == y_test)

print("\nTest Accuracy:", accuracy)



import matplotlib.pyplot as plt

# Show one test image
index = 0  # you can change this to see different digits

# Reshape back to 28x28 for display
image = X_test[index].reshape(28, 28)

plt.imshow(image, cmap='gray')
plt.title(f"Predicted: {predictions[index]}, Actual: {y_test[index]}")
plt.axis('off')
plt.show()