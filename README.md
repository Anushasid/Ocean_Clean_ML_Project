# Ocean Clean ML Project

A machine learning–powered waste classification web application that helps identify ocean and environmental waste from uploaded images. Users upload a photo through a Flask dashboard and receive multi-label predictions (cardboard, glass, metal, plastic, trash, or clean scenes) with confidence scores.

## Features

- **Image upload & prediction** — Upload waste images via a modern web dashboard
- **Multi-label detection** — Detects multiple waste types in a single image above a 50% confidence threshold
- **Clean-scene detection** — Identifies when an area appears free of waste
- **Transfer learning** — Uses MobileNetV2 pre-trained on ImageNet, fine-tuned for waste categories
- **Data augmentation** — Optional script to expand underrepresented categories

## Waste Categories

| Category  | Description                          |
|-----------|--------------------------------------|
| Cardboard | Cardboard and paper-based packaging  |
| Glass     | Glass bottles and containers         |
| Metal     | Metal cans and objects               |
| Plastic   | Plastic bottles, bags, and packaging |
| Trash     | General non-recyclable waste         |
| Clean     | Scene with no significant waste      |

## Tech Stack

- **Backend:** Python, Flask
- **ML:** TensorFlow / Keras, MobileNetV2
- **Image processing:** OpenCV
- **Frontend:** HTML, CSS, JavaScript, Chart.js

## Project Structure

```
Ocean_Clean_ML_Project/
├── README.md
├── requirements.txt
├── .gitignore
├── infowaste.txt              # Project documentation notes
└── project/
    ├── app.py                 # Flask web server
    ├── model.py               # Model loading & inference
    ├── train_model.py         # Train the classification model
    ├── augment_category.py    # Augment images for a category
    ├── waste_model.h5         # Trained model weights
    ├── dataset-resized/       # Training images by category
    ├── templates/
    │   └── index.html         # Web dashboard UI
    └── static/
        └── uploads/           # Uploaded images (runtime)
```

## Prerequisites

- Python 3.10 or later
- pip

## Installation

1. **Clone the repository**

   ```bash
   git clone https://github.com/Anushasid/Ocean_Clean_ML_Project.git
   cd Ocean_Clean_ML_Project/project
   ```

2. **Create and activate a virtual environment**

   ```bash
   python -m venv venv

   # Windows
   venv\Scripts\activate

   # macOS / Linux
   source venv/bin/activate
   ```

3. **Install dependencies**

   ```bash
   pip install -r ../requirements.txt
   ```

4. **Ensure the model file exists**

   The pre-trained model `waste_model.h5` should be in the `project/` folder. If it is missing, train it (see below).

## Usage

### Run the web application

```bash
cd project
python app.py
```

Open your browser and go to **http://127.0.0.1:5050**. Upload an image to get waste classification results.

### Train the model (optional)

If you need to retrain or the model file is missing:

```bash
cd project
python train_model.py
```

Training uses images from `dataset-resized/` with data augmentation and saves `waste_model.h5` when complete.

### Augment dataset images (optional)

To generate extra training images for a specific category:

```bash
cd project
python augment_category.py
```

Edit `SOURCE_DIR` and `OUTPUT_DIR` in `augment_category.py` before running.

## API

| Endpoint   | Method | Description                    |
|------------|--------|--------------------------------|
| `/`        | GET    | Serve the dashboard UI         |
| `/predict` | POST   | Upload image, return JSON predictions |

**Example response:**

```json
{
  "status": "Waste detected.",
  "predictions": [
    { "label": "plastic", "confidence": "87.32" },
    { "label": "glass", "confidence": "62.15" }
  ],
  "image_path": "static/uploads/example.jpg"
}
```

## Model Details

- **Architecture:** MobileNetV2 (frozen base) + GlobalAveragePooling2D + Dense(1024) + Dropout(0.5) + Dense(6, sigmoid)
- **Input size:** 224 × 224 RGB
- **Loss:** Binary cross-entropy (multi-label)
- **Confidence threshold:** 50%

## Dataset

Training images are organized under `project/dataset-resized/` with one folder per category. The dataset includes thousands of images across all six classes.

## License

This project is for educational and environmental awareness purposes.

## Author

[Anushasid](https://github.com/Anushasid)
