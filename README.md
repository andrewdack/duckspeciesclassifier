# Duck Species Classifier

A simple web application for classifying duck species from uploaded images. Currently only trained on Mallards, Wood Ducks, and Mandarin Ducks. pretty buns but works well

## Tech Stack

- **Frontend**: HTML, CSS, JS
- **Backend**: FastAPI (Python)
- **ML Framework**: PyTorch

## Project Structure

```
├── index.html          # Main HTML page
├── styles.css          # CSS styling
├── script.js              # Frontend JavaScript
├── main.py             # FastAPI backend
├── classifier.py             # Pytorch Model
└── requirements.txt    # Python dependencies
```

## Setup Instructions

### Prerequisites

- Python 3.8+
- pip (Python package manager)

### Backend Setup

1. **Create a virtual environment**:

    ```bash
    python3 -m venv venv
    source venv/bin/activate  # On Windows: venv\Scripts\activate
    ```

2. **Install Python dependencies**:

    ```bash
    pip install -r requirements.txt
    ```

## Running the Application

### Start the Backend

```bash
# From the project root directory
python main.py
```

The API will be available at `http://localhost:8000`

## API Endpoints

- `GET /` - Main page
- `POST /predict` - Upload image and get species prediction

## License

MIT
