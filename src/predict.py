
import joblib
import pandas as pd

# Load the complete trained ML pipeline
model = joblib.load("models/best_model.pkl")


def predict_match(input_dict):
    """
    Predict organ transplant match suitability
    using the trained preprocessing and ML pipeline.
    """

    # Convert input dictionary into a DataFrame
    input_df = pd.DataFrame([input_dict])

    # Generate prediction
    prediction = model.predict(input_df)[0]

    # Get prediction probabilities
    probabilities = model.predict_proba(input_df)[0]

    # Find the probability associated with class 1
    positive_class_index = list(model.classes_).index(1)
    probability = probabilities[positive_class_index]

    result = "Suitable" if prediction == 1 else "Not Suitable"

    return result, float(probability)
