from fastapi import FastAPI
import uvicorn
from InsuranceInputSchema import InsuranceInput
import pandas as pd

from model_loader import classifier
from shap_utils import get_top_features
from llm import generate_insights

app = FastAPI()

# HOME

@app.get("/")
def home():
    return {
        "message": "Insurance AI Copilot Running"
    }

# PREDICT

@app.post("/predict")
def predict(data: InsuranceInput):
    data = data.model_dump()
    print(data)


    df = pd.DataFrame([[
        data["age"],
        data["sex"],
        data["bmi"],
        data["children"],
        data["smoker"],
        data["region"],
        data["charges"]
    ]], columns=[
        "age",
        "sex",
        "bmi",
        "children",
        "smoker",
        "region",
        "charges"
    ])

    # PREDICTION

    prediction = int(
        classifier.predict(df)[0]
    )

    probability = float(
        classifier.predict_proba(df)[0][1]
    )

    # RISK LEVEL

    if probability > 0.7:
        risk_level = "HIGH"

    elif probability > 0.4:
        risk_level = "MEDIUM"

    else:
        risk_level = "LOW"

    # SHAP

    top_features = get_top_features(df)

    # READABLE CONTEXT

    gender_map = {
        0: "female",
        1: "male"
    }

    smoker_map = {
        0: "non-smoker",
        1: "smoker"
    }

    region_map = {
        0: "northeast",
        1: "northwest",
        2: "southeast",
        3: "southwest"
    }

    readable_data = {
        "age": data["age"],

        "gender": gender_map[data["sex"]],

        "bmi": data["bmi"],

        "children": data["children"],

        "smoker": smoker_map[data["smoker"]],

        "region": region_map[data["region"]],

        "medical_charges": data["charges"]
    }
    print(readable_data)

    # GEMINI

    # insights = generate_insights(
    #     readable_data,
    #     probability,
    #     risk_level,
    #     top_features
    # )

    # RESPONSE

    return {

        "prediction": prediction,

        "claim_probability": probability,

        "risk_level": risk_level,

        "top_features": top_features,

        # "ai_insights": insights
    }


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)