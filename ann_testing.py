from keras.models import load_model
import tkinter as tk
from PIL import Image, ImageGrab, ImageOps
import numpy as np
import win32gui

# Load ANN model
model = load_model('ann_mnist.h5')

def predict_digit(img):

    # Convert to grayscale
    img = img.convert('L')

    # Invert colors (MNIST style)
    img = ImageOps.invert(img)

    # Resize directly to 28x28
    img = img.resize((28, 28))

    # Convert to numpy array
    img = np.array(img).astype('float32')

    # Normalize
    img = img / 255.0

    # Shape for ANN
    img = img.reshape(1, 28, 28)

    # Predict
    prediction = model.predict(img, verbose=0)[0]

    digit = np.argmax(prediction)
    confidence = np.max(prediction)

    return digit, confidence


class App(tk.Tk):

    def __init__(self):
        super().__init__()

        self.title("ANN Digit Recognizer")

        # Canvas
        self.canvas = tk.Canvas(
            self,
            width=300,
            height=300,
            bg="white",
            cursor="cross"
        )
        self.canvas.grid(row=0, column=0)

        # Result Label
        self.label = tk.Label(
            self,
            text="Draw a Digit",
            font=("Helvetica", 20)
        )
        self.label.grid(row=0, column=1, padx=10)

        # Recognize Button
        self.classify_btn = tk.Button(
            self,
            text="Recognise",
            command=self.classify_handwriting
        )
        self.classify_btn.grid(row=1, column=1)

        # Clear Button
        self.clear_btn = tk.Button(
            self,
            text="Clear",
            command=self.clear_all
        )
        self.clear_btn.grid(row=1, column=0)

        # Draw
        self.canvas.bind("<B1-Motion>", self.draw_lines)

    def clear_all(self):
        self.canvas.delete("all")
        self.label.config(text="Draw a Digit")

    def classify_handwriting(self):

        HWND = self.canvas.winfo_id()

        rect = win32gui.GetWindowRect(HWND)

        x1, y1, x2, y2 = rect

        img = ImageGrab.grab((x1, y1, x2, y2))

        digit, confidence = predict_digit(img)

        self.label.config(
            text=f"{digit} ({int(confidence * 100)}%)"
        )

    def draw_lines(self, event):

        r = 18

        self.canvas.create_oval(
            event.x - r,
            event.y - r,
            event.x + r,
            event.y + r,
            fill="black",
            outline="black"
        )


# Run application
app = App()
app.mainloop()