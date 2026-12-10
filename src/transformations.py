from sklearn.decomposition import PCA
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

# Evaluate function
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

'''
This file covers the transformations that are going to be used for each of the models

Logistic Regression, Support Vector Machine, NN (Neural Network):
    - No transformations (basemodel)
    - Polynomial degree 2 (squares and every pairwise product of features)
    - Polynomial degree 3 (cubes and every 2-way, 3-way products of features)
    - PCA (Principal Component Analysis)
'''

transformation_options = ["none", "poly_2", "poly_3", "pca"]  # List of transformation options for each model

def get_transformation(name):
    if name == "none":
        return []  # No transformation 
    elif name == "poly_2": # StandardScaler is used to standardize the features after polynomial transformation
        return [PolynomialFeatures(degree=2, include_bias=False), StandardScaler()]
    elif name == "poly_3":
        return [PolynomialFeatures(degree=3, include_bias=False), StandardScaler()]
    elif name == "pca":
        return [PCA(n_components=0.95)]  # Retain 95% of variance
    else:
        raise ValueError(f"Unknown transformation: {name}")

def evaluate(model, X_train, y_train, X_validate, y_validate):
    '''
    Returns --> Accuracy | precision | recall | F1 --> DataFrame object using train and validation data
        
    Note: X_test / y_test are never passed in here, test is only scored once on the final model
    '''
    rows = []
    for split, X_split, y_true in [("Train", X_train, y_train), ("Validate", X_validate, y_validate)]:
        y_hat = model.predict(X_split)  # pipeline applies the fitted transformation first, then predicts
        prec, recall, f1, _ = precision_recall_fscore_support(y_true, y_hat, average='binary')
        rows.append({
            "Split": split,
            "Accuracy": accuracy_score(y_true, y_hat),
            "Precision": prec,
            "Recall": recall,
            "F1": f1,
            "Predicted up (%)": 100 * y_hat.mean(),
            "Baseline accuracy (always up)": y_true.mean(),
        })
    return pd.DataFrame(rows).set_index("Split").round(4)

### Self-test: fit each transformation on X_train and check the output shape ###
if __name__ == "__main__":
    # self-test only
    from sklearn.pipeline import make_pipeline
    from main import main

    X_train, X_validate, X_test, y_train, y_validate, y_test = main()

    for name in transformation_options:
        steps = get_transformation(name)

        if len(steps) == 0:
            print(f"{name}: {X_train.shape}")
            continue

        pipeline = make_pipeline(*steps)  # * unpacks the list so each step is its own argument
        Z_train = pipeline.fit_transform(X_train)
        print(f"{name}: {Z_train.shape}")

        if name == "pca":
            pca = pipeline.named_steps["pca"]
            print("  Components kept:", pca.n_components_)
            print("  Variance explained by each:", pca.explained_variance_ratio_.round(3))
            print("  Total variance explained:", round(pca.explained_variance_ratio_.sum(), 3))

