import shap

from model_loader import classifier

explainer = shap.TreeExplainer(classifier)

def get_top_features(df):

    shap_values = explainer.shap_values(df)

    # For classifier class 1
    values = shap_values[:, :, 1]

    contributions = {}

    for feature, value in zip(
        df.columns,
        values[0]
    ):
        contributions[feature] = round(
            float(value),
            4
        )

    top_features = sorted(
        contributions.items(),
        key=lambda x: abs(x[1]),
        reverse=True
    )[:3]

    return top_features