from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
import json
from classifier import DuckClassifier

from PIL import Image
import io

SPECIES_LIST_FILE_PATH = 'species.json'
SPECIES_LIST = ["Mallard", "Wood Duck", "Mandarin Duck"]
# try:
#     # Open the file and load the data
#     with open(SPECIES_LIST_FILE_PATH, 'r') as file:
#         SPECIES_LIST = json.load(file)

# except FileNotFoundError:
#     print(f"Error: The file '{SPECIES_LIST_FILE_PATH}' was not found.")
# except json.JSONDecodeError:
#     print(f"Error: Failed to decode JSON from the file '{SPECIES_LIST_FILE_PATH}'. The JSON data may be malformed.")

app = FastAPI()
if SPECIES_LIST is not None:
    print(SPECIES_LIST)
else:
    raise Exception("species list is none for some reason")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/", response_class=HTMLResponse)
async def root():
    return HTMLResponse(open("./templates/index.html", "r").read())


@app.post("/predict")
async def predict_species(file: UploadFile = File(...)):
    # Read and open the image
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")
    
    # checkpoint = None # for now
    checkpoint = "models/duck_classifier.pth"
    classifier = DuckClassifier(species=SPECIES_LIST, checkpoint_path=checkpoint)

    results = classifier.predict(image)

    resultsOutput = {
        "predicted_species": results[0]["species"], 
        "confidence": results[0]["probability"],
        "top_predictions": results
    }
    return resultsOutput

@app.get("/predict")
async def predict_species_get():
    return {"message": "Please use POST method to upload an image for prediction."}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="localhost", port=8000, reload=True)
