"""
FastAPI Backend for Credit Card Fraud Detection
Uses trained autoencoder model to detect fraudulent transactions.
"""

import os
import pickle
from typing import Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from keras.models import load_model

# =============================================================================
# Constants (must match training)
# =============================================================================
MERCHANT_CATEGORIES = [
    "grocery",
    "fuel",
    "electronics",
    "travel",
    "entertainment",
    "utilities",
    "health",
    "fashion",
    "restaurant",
    "hotel",
    "airline",
    "pharmacy",
    "jewelry",
    "furniture",
    "sports",
    "books",
    "gaming",
    "cosmetics",
    "automotive",
    "insurance",
]
CHANNELS = ["online", "pos", "atm",]
DEVICES = ["mobile", "web", "chip"]
CITIES = [
    # US Cities
    "New York",
    "Los Angeles",
    "Chicago",
    "Houston",
    "Phoenix",
    "Philadelphia",
    "San Antonio",
    "San Diego",
    "Dallas",
    "San Jose",
    "Austin",
    "Seattle",
    "Denver",
    "Boston",
    "Miami",
    "Atlanta",
    "Las Vegas",
    "Portland",
    "Detroit",
    "Minneapolis",
    # Vietnam Cities
    "Ho Chi Minh City",
    "Hanoi",
    "Da Nang",
    "Hai Phong",
    "Can Tho",
    "Bien Hoa",
    "Nha Trang",
    "Hue",
    "Vung Tau",
    "Da Lat",
    # International Cities
    "London",
    "Paris",
    "Tokyo",
    "Sydney",
    "Toronto",
    "Singapore",
    "Hong Kong",
    "Dubai",
    "Seoul",
    "Bangkok",
    "Mumbai",
    "Berlin",
    "Amsterdam",
    "Madrid",
    "Rome",
]
COUNTRIES = ["US", "CA", "GB", "AU", "SG", "JP", "VN", "FR", "DE", "KR", "TH", "IN", "AE", "NL", "ES", "IT", "HK"]

# =============================================================================
# Pydantic Models
# =============================================================================
class Transaction(BaseModel):
    """Raw transaction input."""
    Amount: float = Field(..., gt=0, description="Transaction amount in USD")
    Channel: str = Field(..., description="Transaction channel: online, pos, atm")
    Device: str = Field(..., description="Device type: mobile, web, chip, magstripe, contactless, virtual_card")
    MerchantCategory: str = Field(..., description="Merchant category")
    City: str = Field(..., description="Transaction city")
    Country: str = Field(..., description="Transaction country code")
    CardPresent: Optional[int] = Field(None, ge=0, le=1, description="1 if card present, 0 otherwise")

    class Config:
        json_schema_extra = {
            "example": {
                "Amount": 150.00,
                "Channel": "online",
                "Device": "mobile",
                "MerchantCategory": "electronics",
                "City": "New York",
                "Country": "US",
                "CardPresent": 0,
            }
        }


class PredictionResponse(BaseModel):
    """Prediction result."""
    is_fraud: bool
    label: str
    reconstruction_error: float
    threshold: float
    confidence: str


# =============================================================================
# App Initialization
# =============================================================================
app = FastAPI(
    title="Fraud Detection API",
    description="Detect fraudulent credit card transactions using an autoencoder model.",
    version="1.0.0",
)

# Global model and preprocessors
model = None
numeric_scaler = None
amount_scaler = None
ohe = None
ipca = None
threshold = None


def load_artifacts():
    """Load model and preprocessing artifacts."""
    global model, numeric_scaler, amount_scaler, ohe, ipca, threshold

    model_path = os.environ.get("MODEL_PATH", "models/best_autoencoder.h5")
    config_path = os.environ.get("CONFIG_PATH", "fraud_detection_config.pkl")
    preprocessors_path = os.environ.get("PREPROCESSORS_PATH", "preprocessors.pkl")

    # Load model
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}")
    model = load_model(model_path, compile=False)

    # Load config (threshold)
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config not found at {config_path}")
    with open(config_path, "rb") as f:
        config = pickle.load(f)
    threshold = config["threshold"]

    # Load preprocessors
    if not os.path.exists(preprocessors_path):
        raise FileNotFoundError(f"Preprocessors not found at {preprocessors_path}")
    with open(preprocessors_path, "rb") as f:
        preprocessors = pickle.load(f)
    numeric_scaler = preprocessors["numeric_scaler"]
    amount_scaler = preprocessors["amount_scaler"]
    ohe = preprocessors["ohe"]
    ipca = preprocessors["ipca"]


@app.on_event("startup")
async def startup_event():
    """Load model and artifacts on startup."""
    load_artifacts()


# =============================================================================
# Preprocessing
# =============================================================================
def preprocess_transaction(txn: Transaction) -> np.ndarray:
    """Transform raw transaction to PCA features."""
    # Handle CardPresent default
    card_present = txn.CardPresent
    if card_present is None:
        card_present = 0 if txn.Channel == "online" else 1

    # Build DataFrame row
    data = {
        "Amount": [txn.Amount],
        "CardPresent": [card_present],
        "Channel": [txn.Channel],
        "Device": [txn.Device],
        "MerchantCategory": [txn.MerchantCategory],
        "City": [txn.City],
        "Country": [txn.Country],
    }
    df = pd.DataFrame(data)

    numeric_features = [
        "Amount",
        "CardPresent",
    ]
    categorical_features = [
        "Channel",
        "Device",
        "MerchantCategory",
        "City",
        "Country",
    ]

    # Transform
    num_scaled = numeric_scaler.transform(df[numeric_features])
    cat_encoded = ohe.transform(df[categorical_features])
    features = np.hstack([num_scaled, cat_encoded])
    pca_features = ipca.transform(features)
    amount_scaled = amount_scaler.transform(df[["Amount"]])

    X = np.hstack([pca_features, amount_scaled]).astype(np.float32)
    return X


# =============================================================================
# Endpoints
# =============================================================================
@app.get("/")
async def root():
    """Health check."""
    return {"status": "ok", "message": "Fraud Detection API is running"}


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "healthy"}


@app.post("/predict", response_model=PredictionResponse)
async def predict(transaction: Transaction):
    """
    Predict if a transaction is fraudulent.

    Returns:
        PredictionResponse with fraud label, reconstruction error, and threshold.
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        # Preprocess
        X = preprocess_transaction(transaction)

        # Predict (reconstruct)
        reconstruction = model.predict(X, verbose=0)

        # Calculate reconstruction error
        error = float(np.mean(np.power(X - reconstruction, 2)))

        # Classify
        is_fraud = error > threshold

        # Confidence heuristic
        if is_fraud:
            ratio = error / threshold
            if ratio > 2:
                confidence = "high"
            elif ratio > 1.5:
                confidence = "medium"
            else:
                confidence = "low"
        else:
            ratio = threshold / (error + 1e-10)
            if ratio > 2:
                confidence = "high"
            elif ratio > 1.5:
                confidence = "medium"
            else:
                confidence = "low"

        return PredictionResponse(
            is_fraud=is_fraud,
            label="Fraud" if is_fraud else "Normal",
            reconstruction_error=error,
            threshold=threshold,
            confidence=confidence,
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/model/info")
async def model_info():
    """Get model information."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    return {
        "input_dimension": model.input_shape[1],
        "threshold": threshold,
        "categories": {
            "channels": CHANNELS,
            "devices": DEVICES,
            "merchant_categories": MERCHANT_CATEGORIES,
            "cities": CITIES,
            "countries": COUNTRIES,
        },
    }
