import pandas as pd
import os
from sklearn.svm import SVC
from transformations import get_transformation, transformation_options, evaluate
from sklearn.pipeline import make_pipeline
from main import main


'''
SVM

We are going to be using 4 transformations:
    - none: no transformation
    - poly_2: polynomial degree 2 (squares and every pairwise product of features)
    - poly_3: polynomial degree 3 (cubes and every 2-way, 3-way products of features)
    - pca: Principal Component Analysis (PCA) --> feature reduction

We are also going to be using 6 different regularization strengths (C = inverse regularization strength --> 1/λ ):    
    - C = 0.001 (strong regularization)
    - C = 0.01
    - C = 0.1
    - C = 1 (default)
    - C = 10
    - C = 100 (weak regularization)

every model is trained on X_train | scored on X_train and X_validate
X_test / y_test are NOT used here --> held back until the final model is chosen
'''

C_values = [0.001, 0.01, 0.1, 1, 10, 100]  # strong regularization --> weak regularization

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(SRC_DIR, "Results")

def run_svm(X_train, y_train, X_validate, y_validate):

    rows = []  # one row per model

    for name in transformation_options:
        for C in C_values:
            print(f"Training SVM: {name}, C = {C}")
            # transformation steps (fresh every time) + SVM at the end
            model = make_pipeline(*get_transformation(name), SVC(kernel='linear', C=C))
            '''
            make_pipeline works by applying each step in order without explicitly writing is out. Here is the list of steps:
                1. get_transformation(name) returns a list of steps for the transformation (e.g., PolynomialFeatures, StandardScaler, PCA)
                2. SVC(kernel='linear', C=C) is the final step in the pipeline
            '''
            model.fit(X_train, y_train)  # fits the transformation AND the model on training data only

            scores = evaluate(model, X_train, y_train, X_validate, y_validate)  # Accuracy | precision | recall | F1

            rows.append({
                "Model": "SVM",
                "Transformation": name,
                "Reg Param": "C",
                "Reg Value": C,
                "Features": model[-1].n_features_in_,  # number of features model actually sees
                "Train Accuracy": scores.loc["Train", "Accuracy"],
                "Val Accuracy": scores.loc["Validate", "Accuracy"],
                "Train Precision": scores.loc["Train", "Precision"],
                "Val Precision": scores.loc["Validate", "Precision"],
                "Train Recall": scores.loc["Train", "Recall"],
                "Val Recall": scores.loc["Validate", "Recall"],
                "Train F1": scores.loc["Train", "F1"],
                "Val F1": scores.loc["Validate", "F1"],
                "Val Predicted Up (%)": scores.loc["Validate", "Predicted up (%)"],
            })

    results = pd.DataFrame(rows)

    ### Save the table for the write-up ###
    os.makedirs(RESULTS_DIR, exist_ok=True)
    results.to_csv(os.path.join(RESULTS_DIR, "svm_results.csv"), index=False)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)
    print(results)

    ### Best model by VALIDATION accuracy (never test) ###
    best = results.loc[results["Val Accuracy"].idxmax()]
    print("\nBest SVM model (by validation accuracy):")
    print(best)

    return results

### Self-test: run SVM on its own ###
if __name__ == "__main__":
    from plotting import plot_accuracy_vs_regularization

    X_train, X_validate, X_test, y_train, y_validate, y_test = main()
    results = run_svm(X_train, y_train, X_validate, y_validate)
    plot_accuracy_vs_regularization(results, baseline=y_validate.mean())