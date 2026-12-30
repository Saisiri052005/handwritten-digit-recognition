from keras.models import load_model
import tkinter as tk
from PIL import Image, ImageGrab, ImageOps
import numpy as np
import win32gui

# Load model
model = load_model('cnn_mnist.h5')
def predict_digit(img):

    img = img.convert('L')
    img = ImageOps.invert(img)

    # crop digit area
    bbox = img.getbbox()
    if bbox:
        img = img.crop(bbox)

    # resize keeping shape quality
    img = img.resize((20, 20))

    # create centered 28x28 image
    new_img = Image.new('L', (28, 28), 0)
    new_img.paste(img, (4, 4))

    # slight smoothing (important)
    img = np.array(new_img).astype('float32')

    # normalize
    img /= 255.0

    # reshape
    img = img.reshape(1, 28, 28, 1)

    res = model.predict(img, verbose=0)[0]

    return np.argmax(res), np.max(res)

class App(tk.Tk):

    def __init__(self):
        super().__init__()

        self.x = self.y = 0

        # Canvas
        self.canvas = tk.Canvas(self, width=300, height=300, bg="white", cursor="cross")
        self.canvas.grid(row=0, column=0)

        # Label
        self.label = tk.Label(self, text="Draw", font=("Helvetica", 20))
        self.label.grid(row=0, column=1)

        # Buttons
        self.classify_btn = tk.Button(self, text="Recognise", command=self.classify_handwriting)
        self.classify_btn.grid(row=1, column=1)

        self.button_clear = tk.Button(self, text="Clear", command=self.clear_all)
        self.button_clear.grid(row=1, column=0)

        # Bind draw
        self.canvas.bind("<B1-Motion>", self.draw_lines)

    def clear_all(self):
        self.canvas.delete("all")
        self.label.config(text="Draw")

    def classify_handwriting(self):
        HWND = self.canvas.winfo_id()
        rect = win32gui.GetWindowRect(HWND)

        x1, y1, x2, y2 = rect
        img = ImageGrab.grab((x1, y1, x2, y2))

        digit, acc = predict_digit(img)

        self.label.config(text=f"{digit} ({int(acc*100)}%)")

    def draw_lines(self, event):
        r = 19
        self.canvas.create_oval(
            event.x - r, event.y - r,
            event.x + r, event.y + r,
            fill="black",
            outline="black"
        )


app = App()
app.mainloop()