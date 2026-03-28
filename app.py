from flask import Flask, request
import os
from werkzeug.utils import secure_filename
from ultralytics import YOLO


# Load your trained YOLO model
model = YOLO(r"best.pt")

# If model.names doesn’t load automatically, uncomment below and set manually
# model.names = {0: "glioma", 1: "meningioma", 2: "pituitary"}

app = Flask(__name__)

# Folders for uploads and results
UPLOAD_FOLDER = "uploadws"
RESULT_FOLDER = "static/resultws"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


@app.route("/")
def index():
    return '''
    <h2>Upload Brain MRI/CT for Tumor Detection</h2>
    <form method="POST" action="/predict" enctype="multipart/form-data">
        <input type="file" name="file" accept="image/*">
        <input type="submit" value="Upload">
    </form>
    '''

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return "No file uploaded", 400

    file = request.files["file"]
    if file.filename == "":
        return "No file selected", 400

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)

    # Run prediction
    results = model.predict(filepath, save=True, project=RESULT_FOLDER, name="runs", exist_ok=True)

    # Get output image path
    save_dir = results[0].save_dir
    output_filename = os.path.basename(results[0].path)
    output_path = os.path.join(save_dir, output_filename)

    # Make relative path for Flask
    rel_path = output_path.replace("\\", "/").split("static/")[-1]

    # Collect detection results
    detections = []
    for box in results[0].boxes:
        cls = int(box.cls[0])  # class index
        conf = float(box.conf[0])  # confidence
        label = model.names[cls]   # class label
        detections.append(f"{label}: {conf:.2f}")

    detection_text = "<br>".join(detections) if detections else "No tumor detected."

    return f"""
    <h2>Prediction Complete</h2>
    <p>Input File: {filename}</p>
    <img src="/static/{rel_path}" width="500">
    <h3>Detections:</h3>
    <p>{detection_text}</p>
    """


if __name__ == "__main__":
    app.run(debug=True)