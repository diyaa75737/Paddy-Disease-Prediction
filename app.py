
import os
import uuid
import torch
import timm
from PIL import Image
from flask import Flask, render_template, request
from werkzeug.utils import secure_filename

from model import create_model, transform, CLASS_NAMES

app = Flask(__name__)

UPLOAD_FOLDER = os.path.join("static", "uploads")
MODEL_PATH = "Final_model.pth"

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Create model and load your trained weights
model = create_model()

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "Final_model.pth is missing. Put it in the project folder."
    )

checkpoint = torch.load(MODEL_PATH, map_location=device)

# Your checkpoint was previously identified as a raw state dictionary.
if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
    checkpoint = checkpoint["state_dict"]
elif isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
    checkpoint = checkpoint["model_state_dict"]

# Handle checkpoints saved from DataParallel, if present.
if isinstance(checkpoint, dict) and all(
    key.startswith("module.") for key in checkpoint
):
    checkpoint = {
        key.replace("module.", "", 1): value
        for key, value in checkpoint.items()
    }

model.load_state_dict(checkpoint, strict=True)
model.to(device)
model.eval()

print("Trained GhostNetV3 loaded successfully!")
print("Device:", device)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    if "file" not in request.files:
        return "Please select an image."

    file = request.files["file"]

    if file.filename == "":
        return "Please select an image."

    allowed_extensions = {"jpg", "jpeg", "png"}
    extension = file.filename.rsplit(".", 1)[-1].lower()

    if extension not in allowed_extensions:
        return "Please upload a JPG, JPEG, or PNG image."

    original_name = secure_filename(file.filename)
    filename = str(uuid.uuid4()) + "_" + original_name
    filepath = os.path.join(UPLOAD_FOLDER, filename)

    file.save(filepath)

    try:
        image = Image.open(filepath).convert("RGB")

        # Use the same transform as the Colab training notebook.
        image_tensor = transform(image).unsqueeze(0).to(device)

        with torch.inference_mode():
            outputs = model(image_tensor)
            probabilities = torch.softmax(outputs, dim=1)[0]

        # Sort all six predictions from highest to lowest.
        scores, indices = torch.sort(
            probabilities,
            descending=True
        )

        top_predictions = []

        for score, index in zip(scores[:3], indices[:3]):
            top_predictions.append({
                "name": CLASS_NAMES[index.item()],
                "confidence": round(score.item() * 100, 2)
            })

        prediction = top_predictions[0]["name"]
        confidence = top_predictions[0]["confidence"]

        # Print diagnostic results in the VS Code terminal.
        print("\nUploaded image:", original_name)
        print("Top predictions:")

        for item in top_predictions:
            print(item["name"], ":", item["confidence"], "%")

        return render_template(
            "result.html",
            prediction=prediction,
            confidence=confidence,
            top_predictions=top_predictions,
            image_path=filename
        )

    except Exception as error:
        return f"Prediction error: {error}"


if __name__ == "__main__":
    app.run(debug=True)
