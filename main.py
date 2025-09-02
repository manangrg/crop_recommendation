import os
import joblib
import uvicorn
import pandas as pd
from fastapi import FastAPI, HTTPException, Security
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel
from dotenv import load_dotenv
from pyngrok import ngrok
import asyncio

# --- 1. Load Configuration from .env file ---
load_dotenv()

SERVER_HOST = os.getenv("SERVER_HOST", "0.0.0.0")
SERVER_PORT = int(os.getenv("SERVER_PORT", 8000))
BEARER_TOKEN = os.getenv("BEARER_TOKEN")
NGROK_AUTHTOKEN = os.getenv("NGROK_AUTHTOKEN")

MODEL_DIR = os.getenv("MODEL_DIR", "models")
MODEL_PATH = os.path.join(MODEL_DIR, os.getenv("MODEL_NAME"))
ENCODER_PATH = os.path.join(MODEL_DIR, os.getenv("ENCODER_NAME"))
SCALER_PATH = os.path.join(MODEL_DIR, os.getenv("SCALER_NAME"))
COLUMNS_PATH = os.path.join(MODEL_DIR, os.getenv("COLUMNS_NAME"))
NUMERIC_COLUMNS_PATH = os.path.join(MODEL_DIR, os.getenv("NUMERIC_COLUMNS_NAME"))

# --- 2. Initialize FastAPI App ---
app = FastAPI(
    title="Crop Recommendation API",
    description="An API to predict the top 3 most suitable crops based on environmental data.",
    version="1.0.0"
)

# --- 3. Bearer Token Security ---
security = HTTPBearer()

def verify_token(credentials: HTTPAuthorizationCredentials = Security(security)):
    """Checks if the provided Bearer token is valid."""
    if credentials.scheme != "Bearer" or credentials.credentials != BEARER_TOKEN:
        raise HTTPException(
            status_code=403, detail="Invalid or missing Bearer token"
        )
    return credentials.credentials

# --- 4. Load Model and Preprocessors ---
try:
    model = joblib.load(MODEL_PATH)
    label_encoder = joblib.load(ENCODER_PATH)
    scaler = joblib.load(SCALER_PATH)
    model_columns = joblib.load(COLUMNS_PATH)
    numeric_columns = joblib.load(NUMERIC_COLUMNS_PATH)
    print("✅ Model and preprocessors loaded successfully!")
except FileNotFoundError as e:
    print(f"❌ Error loading files: {e}")
    print("Please run the training script first to generate the necessary .pkl files.")
    model = label_encoder = scaler = model_columns = numeric_columns = None

# --- 5. Define Input and Output Schemas ---
class CropInput(BaseModel):
    Temperature: float
    Moisture: float
    Rainfall: float
    PH: float
    Nitrogen: float
    Phosphorous: float
    Potassium: float
    Carbon: float
    Soil: str

class CropOutput(BaseModel):
    rank: int
    crop: str
    confidence: str

# --- 6. Prediction Endpoint ---
@app.post("/predict", response_model=list[CropOutput], dependencies=[Security(verify_token)])
async def predict_crop(data: CropInput):
    """
    Predicts the top 3 most suitable crops based on input data.
    Requires a valid Bearer token in the 'Authorization' header.
    """
    if not all([model, label_encoder, scaler, model_columns, numeric_columns]):
        raise HTTPException(status_code=503, detail="Model is not available. Please check server logs.")

    try:
        input_df = pd.DataFrame([data.dict()])

        # Feature Engineering (must match the training script)
        input_df['N_P_ratio'] = input_df['Nitrogen'] / (input_df['Phosphorous'] + 1)
        input_df['N_K_ratio'] = input_df['Nitrogen'] / (input_df['Potassium'] + 1)
        input_df['P_K_ratio'] = input_df['Phosphorous'] / (input_df['Potassium'] + 1)
        input_df['Rain_Temp_ratio'] = input_df['Rainfall'] / (input_df['Temperature'] + 1)
        input_df['Moisture_PH'] = input_df['Moisture'] * input_df['PH']

        input_df_processed = pd.get_dummies(input_df, columns=['Soil'])
        input_df_aligned = input_df_processed.reindex(columns=model_columns, fill_value=0)
        
        # Use the loaded numeric_columns list for scaling
        input_df_aligned[numeric_columns] = scaler.transform(input_df_aligned[numeric_columns])

        pred_proba = model.predict_proba(input_df_aligned)[0]

        top3_indices = pred_proba.argsort()[-3:][::-1]
        top3_crops = label_encoder.inverse_transform(top3_indices)
        top3_confidences = pred_proba[top3_indices]

        response = [
            CropOutput(
                rank=i + 1,
                crop=crop,
                confidence=f"{confidence:.2%}"
            ) for i, (crop, confidence) in enumerate(zip(top3_crops, top3_confidences))
        ]
        return response

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An error occurred during prediction: {e}")

# --- 7. Health Check Endpoint ---
@app.get("/")
def read_root():
    return {"status": "Crop Recommendation API is running."}

# --- 8. Ngrok Tunnel and Uvicorn Server ---
async def main():
    """Main function to run ngrok and uvicorn together."""
    if NGROK_AUTHTOKEN:
        try:
            # IMPROVEMENT: Disconnect any existing tunnels before starting a new one
            for tunnel in ngrok.get_tunnels():
                ngrok.disconnect(tunnel.public_url)
                print(f"🔌 Disconnected existing tunnel: {tunnel.public_url}")

            ngrok.set_auth_token(NGROK_AUTHTOKEN)
            public_url_obj = ngrok.connect(SERVER_PORT, "http")
            public_url = public_url_obj.public_url
            
            print("\n" + "="*50)
            print("🚀 SERVER IS RUNNING AND PUBLICLY ACCESSIBLE!")
            print(f"🔑 Bearer Token: {BEARER_TOKEN}")
            print(f"🔗 Public URL: {public_url}")
            print(f"🎯 Prediction Endpoint: {public_url}/predict")
            print("="*50 + "\n")

        except Exception as e:
            print(f"❌ Ngrok error: {e}")
            print("Continuing without a public URL.")
    else:
        print("⚠️ Ngrok authtoken not found in .env file. Skipping public URL creation.")
    
    config = uvicorn.Config(app, host=SERVER_HOST, port=SERVER_PORT)
    server = uvicorn.Server(config)
    await server.serve()

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nShutting down server.")
        ngrok.disconnect()

