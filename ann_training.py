# Import NumPy library
import numpy as np

# Import MNIST dataset
from keras.datasets import mnist

# Import Sequential model
from keras.models import Sequential

# Import ANN layers
from keras.layers import Flatten, Dense

# Load MNIST dataset
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Normalize training images
x_train = x_train / 255.0

# Normalize testing images
x_test = x_test / 255.0

# Create ANN model
model = Sequential()

# Input layer + Flatten layer
# Converts 28x28 image into 784 values
model.add(Flatten(input_shape=(28, 28)))

# First hidden layer
# 128 neurons with ReLU activation
model.add(Dense(128, activation='relu'))

# Second hidden layer
# 64 neurons with ReLU activation
model.add(Dense(64, activation='relu'))

# Output layer
# 10 neurons for digits 0-9
# Softmax gives probability for each digit
model.add(Dense(10, activation='softmax'))

# Compile the ANN model
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Train the model
model.fit(
    x_train,
    y_train,
    epochs=20,
    validation_data=(x_test, y_test)
)

# Evaluate model performance
loss, accuracy = model.evaluate(x_test, y_test)

# Display accuracy
print("ANN Accuracy:", accuracy)

# Save trained model
model.save("ann_mnist.h5")