# X-Ray Fracture Detection & LLLT Recommendation System

An intelligent web-based system for analyzing bone X-ray images to detect fractures, predict patient age groups, assess fracture severity, and recommend optimized Low-Level Laser Therapy (LLLT) parameters.

## Features

- **AI-Powered Fracture Detection**: Uses deep learning (CNN with transfer learning) to identify fractures in X-ray images
- **Age Group Prediction**: Analyzes bone patterns to estimate patient age category
- **Severity Analysis**: Evaluates fracture characteristics and calculates intensity scores
- **LLLT Recommendations**: Provides personalized treatment parameters based on medical guidelines
- **Professional Web Interface**: Clean, responsive UI with medical-themed design
- **PDF Report Generation**: Downloadable structured medical reports
- **Safety & Ethics**: Built-in disclaimers and safety checks

## Technology Stack

- **Backend**: Python Flask
- **AI/ML**: TensorFlow, Keras, OpenCV
- **Frontend**: HTML5, CSS3
- **Image Processing**: Pillow, NumPy
- **Reporting**: ReportLab

## Installation

1. Clone or download the project
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Train the model (if needed):
   ```bash
   python train.py
   ```
4. Run the application:
   ```bash
   python app.py
   ```
5. Open your browser and go to `http://localhost:5000`

## Usage

1. Upload an X-ray image (PNG/JPG/JPEG)
2. Optionally enter a patient ID
3. Click "Analyze Image"
4. View results including fracture detection, severity, and LLLT recommendations
5. Download a PDF report

## Dataset
Link for Dataset: https://www.kaggle.com/datasets/orvile/bone-fracture-dataset

The system is trained on a dataset of normal and fractured bone X-ray images. The dataset should be organized as:
```
Dataset/
├── fracture/
│   ├── image1.png
│   ├── image2.png
│   └── ...
└── normal/
    ├── image1.png
    ├── image2.png
    └── ...
```

## Model Architecture

- Base: VGG16 (pretrained on ImageNet)
- Custom layers: Dense(512), Dropout(0.5), Dense(1, sigmoid)
- Input: 224x224 RGB images
- Output: Binary classification (Normal/Fractured)

## Safety & Disclaimer

This system is designed for research and demonstration purposes only. It should not be used for actual medical diagnosis or treatment. Always consult qualified healthcare professionals.

## License

This project is for educational purposes. Please ensure compliance with medical data privacy laws and ethical guidelines.
