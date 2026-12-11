import pandas as pd
import os
from sklearn.neural_network import MLPClassifier
from transformations import get_transformation, transformation_options, evaluate
from sklearn.pipeline import make_pipeline
from main import main


'''
Neural Network

We are going to be using 4 transformations:
    - none: no transformation
    - poly_2: polynomial degree 2 (squares and every pairwise product of features)
    - poly_3: polynomial degree 3 (cubes and every 2-way, 3-way products of features)
    - pca: Principal Component Analysis (PCA) --> feature reduction

We are also going to be using 6 different regularization strengths (alpha = L2 penalty on the weights --> λ):
    - alpha = 0.0001 (weak regularization, default)
    - alpha = 0.001
    - alpha = 0.01
    - alpha = 0.1
    - alpha = 1
    - alpha = 10 (strong regularization)

REMEMBER: alpha works in the OPPOSITE direction of C (larger alpha = stronger regularization)

Same network as the base model: one hidden layer of 100 neurons (ReLU activation, Adam optimizer)
max_iter raised from 2000 to 5000 --> PCA with alpha = 0.001 did not converge within 2000 iterations

every model is trained on X_train | scored on X_train and X_validate
X_test / y_test are NOT used here --> held back until the final model is chosen
'''

alpha_values = [0.0001, 0.001, 0.01, 0.1, 1, 10]  # weak regularization --> strong regularization

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(SRC_DIR, "Results")

def run_nn(X_train, y_train, X_validate, y_validate):

    rows = []  # one row per model

    for name in transformation_options:
        for alpha in alpha_values:
            print(f"Training Neural Network: {name}, alpha = {alpha}")
            # transformation steps (fresh every time) + neural network at the end
            model = make_pipeline(
                *get_transformation(name),
                MLPClassifier(hidden_layer_sizes=(100,), alpha=alpha, max_iter=5000, random_state=42)
            )
            '''
            make_pipeline works by applying each step in order without explicitly writing it out. Here is the list of steps:
                1. get_transformation(name) returns a list of steps for the transformation (e.g., PolynomialFeatures, StandardScaler, PCA)
                2. MLPClassifier(...) is the final step in the pipeline
                    - max_iter=5000 --> enough iterations for the optimizer to converge
                    - random_state=42 --> same starting weights every run, so results are reproducible
            '''
            model.fit(X_train, y_train)  # fits the transformation AND the model on training data only

            scores = evaluate(model, X_train, y_train, X_validate, y_validate)  # Accuracy | precision | recall | F1

            rows.append({
                "Model": "Neural Network",
                "Transformation": name,
                "Reg Param": "alpha",
                "Reg Value": alpha,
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
    results.to_csv(os.path.join(RESULTS_DIR, "neural_network_results.csv"), index=False)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)
    print(results)

    ### Best model by VALIDATION accuracy (never test) ###
    best = results.loc[results["Val Accuracy"].idxmax()]
    print("\nBest Neural Network model (by validation accuracy):")
    print(best)

    return results

### Self-test: run the neural network on its own ###
if __name__ == "__main__":
    from plotting import plot_accuracy_vs_regularization

    X_train, X_validate, X_test, y_train, y_validate, y_test = main()
    results = run_nn(X_train, y_train, X_validate, y_validate)
    plot_accuracy_vs_regularization(results, baseline=y_validate.mean())
