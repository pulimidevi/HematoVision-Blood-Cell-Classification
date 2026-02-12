from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
import cv2

app = Flask(__name__)

# Load trained model
model = tf.keras.models.load_model("blood_cell.h5")

# Class names (must match your dataset folder names)
classes = ["eosinophil", "lymphocyte", "monocyte", "neutrophil"]

@app.route("/")
def home():
    return render_template("home.html")

@app.route("/predict", methods=["POST"])
def predict():
    file = request.files["file"]

    # Convert image
    img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
    img = cv2.resize(img, (224, 224))
    img = img / 255.0
    img = np.reshape(img, [1, 224, 224, 3])

    # Predict
    prediction = model.predict(img)
    result = classes[np.argmax(prediction)]

    return render_template("result.html", prediction=result)

if __name__ == "__main__":
    app.run(debug=True)
