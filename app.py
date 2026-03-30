from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import logging
import pickle

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Load pipeline (vectorizer + model bundled together)
with open("model.pkl", "rb") as f:
    pipeline = pickle.load(f)
logger.info("Model pipeline loaded successfully")

class PredictRequest(BaseModel):
    text: str

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Validate that the loaded object behaves like a model
    assert hasattr(pipeline, "predict"), "Loaded object is not a valid sklearn pipeline"
    logger.info("Application startup complete — pipeline validated")
    yield
    logger.info("Application shutting down")

app = FastAPI(lifespan=lifespan) 

# Verify the API is running
@app.get("/")
def home():
    return {"message": "ML API is running"}

# Verify that the model is loaded and functional
@app.get("/health")
def health():
    try:
        pipeline.predict(["test"])
        logger.info("Health check passed")
        return {"status": "ok", "model_loaded": True}
    except Exception as e:
        logger.warning(f"Health check failed: {e}")
        raise HTTPException(status_code=503, detail=f"Model not ready: {str(e)}")

# Accepts text input and returns classification + confidence
@app.post("/predict")
def predict(request: PredictRequest):
    try:
        prediction = pipeline.predict([request.text])[0]
        proba = pipeline.predict_proba([request.text])[0]
        confidence = round(float(max(proba)), 4)
        label = "spam" if prediction == 1 else "ham"
        logger.info(f"Prediction: {label} | Confidence: {confidence} | Empty: {not request.text.strip()}")
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

    return {
        "prediction": label,
        "confidence": confidence,
        "empty_input": not request.text.strip(),
    }