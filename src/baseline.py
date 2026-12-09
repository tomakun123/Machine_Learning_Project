import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

from main import main

FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Figures")


def evaluate(model, X_train, y_train, X_validate, y_validate):
    '''
    Accuracy, precision, recall and F1 on train and validation (class 1 = next day up)
    --> reusable for every model in the regularization / transformation sweeps
    '''
    rows = []
    for split, X_split, y_true in [("Train", X_train, y_train), ("Validate", X_validate, y_validate)]:
        y_hat = model.predict(X_split)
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


def print_coefficients(model, feature_names):
    '''
    Intercept + one weight per feature, sorted by size (sign kept)
    --> only works for linear models (logistic regression, linear-kernel SVM)
    '''
    print("Intercept:", round(model.intercept_[0], 4))
    coefficients = pd.Series(model.coef_.ravel(), index=feature_names, name="Coefficient")
    print(coefficients.sort_values(key=np.abs, ascending=False).round(4))


def run_base_models():
    ### Retrieve dataset from main ###
    X_train, X_validate, X_test, y_train, y_validate, y_test = main()  # X_test / y_test stay unused until the final model is chosen

    ##### Logistic Regression Base Model #####
    # no feature transformations, no regularization (C = 1/lambda, so C = inf turns it off)
    logreg = LogisticRegression(C=np.inf, max_iter=1000)
    logreg.fit(X_train, y_train)

    print("\n##### Logistic Regression (C = inf) #####")
    print(evaluate(logreg, X_train, y_train, X_validate, y_validate))
    print_coefficients(logreg, X_train.columns)

    ##### Support Vector Machine Base Model #####
    # linear kernel = no feature transformation; SVM always has some regularization, so sklearn default C = 1
    svm = SVC(kernel='linear', C=1.0)
    svm.fit(X_train, y_train)

    print("\n##### SVM (linear kernel, C = 1) #####")
    print(evaluate(svm, X_train, y_train, X_validate, y_validate))
    print("Support vectors (down, up):", svm.n_support_)
    print_coefficients(svm, X_train.columns)

    ##### Neural Network Base Model #####
    # one hidden layer of 100 neurons, no L2 regularization (alpha = 0)
    mlp = MLPClassifier(hidden_layer_sizes=(100,), alpha=0.0, max_iter=2000, random_state=42)
    mlp.fit(X_train, y_train)

    print("\n##### Neural Network (100 hidden, alpha = 0) #####")
    print(evaluate(mlp, X_train, y_train, X_validate, y_validate))

    ### Training Loss Curve ###
    print("Iterations used:", mlp.n_iter_)
    print("Final training loss:", round(mlp.loss_, 4))

    os.makedirs(FIG_DIR, exist_ok=True)
    plt.plot(mlp.loss_curve_, color='green')
    plt.xlabel('Iteration')
    plt.ylabel('Training loss (log loss)')
    plt.title('Neural Network Training Loss vs Number of Iterations')
    plt.grid()
    plt.savefig(os.path.join(FIG_DIR, "mlp_base_loss_curve.png"), dpi=150, bbox_inches='tight')  # saved for the write-up
    plt.show()


if __name__ == "__main__":
    run_base_models()