import joblib
import pandas as pd
import time
import os

from datetime import datetime
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator


# Load trained model
BASE = os.path.dirname(os.path.abspath(__file__))
model = joblib.load(os.path.join(BASE, "house_model_v1.joblib"))
info = joblib.load(os.path.join(BASE, "model_info.joblib"))
LOG_FILE = os.path.join(BASE, "prediction_log_v2.csv")

app = FastAPI(title="House Price Prediction")


# Input validation
class House(BaseModel):
    model_config = ConfigDict(extra="forbid")

    GrLivArea: float = Field(gt=0, le=20000, allow_inf_nan=False)
    TotalBsmtSF: float = Field(ge=0, le=20000, allow_inf_nan=False)
    OverallQual: int = Field(ge=1, le=10)
    BedroomAbvGr: int = Field(ge=0, le=20)
    FullBath: int = Field(ge=0, le=10)
    GarageCars: int = Field(ge=0, le=10)
    YearBuilt: int = Field(ge=1800, le=datetime.now().year)
    BldgType: str
    Neighborhood: str

    @field_validator("BldgType")
    @classmethod
    def known_type(cls, v):
        if v not in info["bldg_types"]:
            raise ValueError("Unknown building type. Allowed: " + ", ".join(info["bldg_types"]))
        return v

    @field_validator("Neighborhood")
    @classmethod
    def known_neighborhood(cls, v):
        if v not in info["neighborhoods"]:
            raise ValueError("Unknown neighborhood. Allowed: " + ", ".join(info["neighborhoods"]))
        return v


# Simple web form
@app.get("/", response_class=HTMLResponse)
def home():
    return """
    <html>
    <head>
        <title>House Price Predictor</title>
        <style>
            body {
                font-family: Arial;
                background: #f2f4f8;
                text-align: center;
            }
            .box {
                background: white;
                width: 350px;
                margin: 40px auto;
                padding: 25px;
                border-radius: 10px;
            }
            input {
                width: 90%;
                padding: 8px;
                margin: 6px;
            }
            button {
                background: #315b96;
                color: white;
                padding: 10px 25px;
                border: none;
                cursor: pointer;
            }
            #result {
                color: green;
                font-weight: bold;
                margin-top: 15px;
            }
        </style>
    </head>

    <body>
        <div class="box">
            <h2>House Price Predictor</h2>
            <p><small>Estimate from historical data (Ames, Iowa), not a formal valuation or today's transaction price.</small></p>

            <form id="houseForm">
                <input id="GrLivArea" type="number" placeholder="Living Area (sq ft)" required>
                <input id="TotalBsmtSF" type="number" placeholder="Basement Area (sq ft)" required>
                <input id="OverallQual" type="number" placeholder="Quality (1-10)" required>
                <input id="BedroomAbvGr" type="number" placeholder="Bedrooms" required>
                <input id="FullBath" type="number" placeholder="Bathrooms" required>
                <input id="GarageCars" type="number" placeholder="Garage Cars" required>
                <input id="YearBuilt" type="number" placeholder="Year Built" required>
                <input id="BldgType" type="text" placeholder="Building Type (e.g. 1Fam)" required>
                <input id="Neighborhood" type="text" placeholder="Neighborhood (e.g. CollgCr)" required>

                <button type="submit">Predict Price</button>
            </form>

            <p id="result"></p>
        </div>

        <script>
            document.getElementById("houseForm").onsubmit = async function(e) {
                e.preventDefault();

                const data = {};
                const fields = [
                    "GrLivArea", "TotalBsmtSF", "OverallQual",
                    "BedroomAbvGr", "FullBath", "GarageCars", "YearBuilt"
                ];

                fields.forEach(f => {
                    data[f] = Number(document.getElementById(f).value);
                });

                data.BldgType = document.getElementById("BldgType").value;
                data.Neighborhood = document.getElementById("Neighborhood").value;

                try {
                    const response = await fetch("/predict", {
                        method: "POST",
                        headers: {"Content-Type": "application/json"},
                        body: JSON.stringify(data)
                    });

                    const result = await response.json();

                    if (!response.ok) {
                        const details = Array.isArray(result.detail)
                            ? result.detail.map(d => d.loc[d.loc.length - 1] + ": " + d.msg).join("; ")
                            : "Please check your input values.";
                        throw new Error(details);
                    }

                    document.getElementById("result").innerText =
                        "Estimated Price: $" +
                        result["Predicted Price"].toLocaleString("en-US") + " USD";

                } catch (error) {
                    document.getElementById("result").innerText = error.message;
                }
            };
        </script>
    </body>
    </html>
    """


# REST API
@app.post("/predict")
def predict_price(house: House):

    start = time.time()

    values = house.model_dump()
    data = pd.DataFrame([values])[info["feature_cols"]]
    prediction = model.predict(data)[0]

    latency = time.time() - start

    # Save predictions for monitoring
    log = pd.DataFrame([{
        **values,
        "Predicted Price": prediction,
        "Latency": latency,
        "Date": datetime.now()
    }])

    log.to_csv(
        LOG_FILE,
        mode="a",
        header=not os.path.exists(LOG_FILE),
        index=False
    )

    return {
        "Predicted Price": round(float(prediction), 2),
        "Currency": "USD",
        "Area Unit": "sq ft",
        "Latency": round(latency, 4)
    }

