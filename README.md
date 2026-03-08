# 🦆 Duck Species Classifier

A simple web application for classifying duck species from uploaded images.

## Tech Stack

- **Frontend**: HTML, CSS, Vanilla JavaScript
- **Backend**: FastAPI (Python)
- **ML Framework**: PyTorch or TensorFlow (to be implemented)

## Project Structure

```
duckSpecies/
├── index.html          # Main HTML page
├── styles.css          # CSS styling
├── app.js              # Frontend JavaScript
├── main.py             # FastAPI backend
└── requirements.txt    # Python dependencies
```

## Setup Instructions

### Prerequisites

- Python 3.8+
- pip (Python package manager)

### Backend Setup

1. **Create a virtual environment** (recommended):

    ```bash
    python3 -m venv venv
    source venv/bin/activate  # On Windows: venv\Scripts\activate
    ```

2. **Install Python dependencies**:

    ```bash
    pip install -r requirements.txt
    ```

3. **Add ML framework** (when ready):
    - For PyTorch: Uncomment PyTorch lines in `requirements.txt` and run `pip install torch torchvision`
    - For TensorFlow: Uncomment TensorFlow line in `requirements.txt` and run `pip install tensorflow`

## Running the Application

### Start the Backend

```bash
# From the project root directory
python main.py
```

The API will be available at `http://localhost:8000`

API Documentation: `http://localhost:8000/docs`

### Start the Frontend

Simply open `index.html` in a web browser, or use a simple HTTP server:

```bash
# Python 3
python -m http.server 3000

# Or use any other local server
# Visit http://localhost:3000
```

## API Endpoints

- `GET /` - Health check
- `POST /predict` - Upload image and get species prediction
- `GET /species` - Get list of all supported duck species

## Current Status

⚠️ **Note**: The backend is minimal - you'll need to add your model logic in the `/predict` endpoint in `main.py`.

## Next Steps

1. Choose your ML framework (PyTorch or TensorFlow)
2. Train or load a pre-trained model for duck species classification
3. Update the `DuckClassifier` class in `main.py`:
    - Initialize the model in `__init__`
    - Update `preprocess_image` with proper normalization
    - Replace the placeholder logic in `predict` with actual model inference

## Adding Your Model

### For PyTorch:

```python
import torch
import torchvision.transforms as transforms

class DuckClassifier:
    def __init__(self):
        self.model = torch.load('path/to/model.pth')
        self.model.eval()
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
```

### For TensorFlow:

```python
import tensorflow as tf

class DuckClassifier:
    def __init__(self):
        self.model = tf.keras.models.load_model('path/to/model.h5')
```

## Features

- ✅ Drag and drop image upload
- ✅ Image preview before prediction
- ✅ Confidence scores for predictions
- ✅ Top 3 alternative predictions
- ✅ Responsive design
- ✅ Error handling
- ✅ In-memory processing (no persistent storage)

## Future Enhancements

- [ ] Implement actual ML model
- [ ] Add model training pipeline
- [ ] Support for multiple image formats
- [ ] Batch processing
- [ ] Export results
- [ ] Dark mode
- [ ] Database for storing predictions (optional)

## Development

To make changes:

1. Edit `styles.css` for styling changes
2. Reload the browser to see frontend changes
3. Restart the backend server after modifying `main.py`

## License

MIT
