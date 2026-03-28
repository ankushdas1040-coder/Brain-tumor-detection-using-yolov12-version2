# Brain Tumor Detection Web App

This repository contains a simple web application for detecting brain tumors from MRI/CT scan images. It utilizes a custom-trained YOLO (You Only Look Once) object detection model to identify and classify tumors in the uploaded images.

## Features

- **Upload Interface**: A simple web form to upload brain MRI or CT scan images.
- **Automated Detection**: Processes the uploaded image using a custom-trained YOLO model (`best.pt`).
- **Results Display**: Shows the input image augmented with bounding boxes around the detected tumors and displays the classification label and confidence score. The model is capable of detecting classes such as `glioma`, `meningioma`, and `pituitary`.

## Technologies Used

- **Python**: The core programming language.
- **Flask**: A lightweight web framework serving the application.
- **Ultralytics YOLO**: Deep learning framework used for object detection and inference.
- **Werkzeug**: Utility used for securely processing uploaded files.

## Project Structure

- `app.py`: The main Flask application file handling web requests, file uploads, and model inference.
- `best.pt`: The optimized, custom-trained YOLO model weights.
- `yolo12l.pt`: Pre-trained YOLO model weights (likely used as a base model during training).
- `Training.ipynb` / `Untitled0.ipynb`: Jupyter Notebooks containing the data preparation and YOLO training pipeline.
- `uploadws/`: Directory for caching uploaded user images.
- `static/resultws/runs/`: Directory where the model outputs the visualization masks (images with detection bounding boxes).

## Setup & Installation

1. **Prerequisites**: Ensure you have Python installed on your system.
2. **Install Dependencies**: Install the required Python packages via pip:
   ```bash
   pip install flask werkzeug ultralytics
   ```
   *(Note: Ultralytics requires PyTorch. We recommend installing a version of PyTorch compatible with your hardware (CPU or GPU) prior to running the app).*

## Usage

1. **Start the Application**: Navigate to the directory containing this project in your terminal and run the Flask app:
   ```bash
   python app.py
   ```
2. **Access the Web Interface**: Once the server starts correctly, open your web browser and visit `http://127.0.0.1:5000/` (or `localhost:5000`).
3. **Run a Prediction**: Use the file input on the main page to upload a brain MRI/CT scan image and click "Upload".
4. **View Results**: The application will process the image, detect any tumors, and present you with the saved prediction image along with text summaries of the detected classes.
