import google.generativeai as genai

from dotenv import load_dotenv

import os

load_dotenv()

genai.configure(
    api_key=os.getenv("GEMINI_API_KEY")
)

model = genai.GenerativeModel(
    "gemini-1.5-flash"
)

def generate_insights(
    readable_data,
    probability,
    risk_level,
    top_features
):

    prompt = f"""
    You are an insurance underwriting analyst.

    Customer Data:
    {readable_data}

    Claim Probability:
    {probability}

    Risk Level:
    {risk_level}

    Important Risk Factors:
    {top_features}

    Explain:
    1. Why this customer is risky or safe
    2. Health interpretation
    3. Insurance recommendation
    4. Short underwriting summary
    """

    response = model.generate_content(prompt)

    return response.text