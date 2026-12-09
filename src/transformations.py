from sklearn.decomposition import PCA
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

# self-test only
from sklearn.pipeline import make_pipeline
from main import main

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

### Self-test: fit each transformation on X_train and check the output shape ###
if __name__ == "__main__":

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