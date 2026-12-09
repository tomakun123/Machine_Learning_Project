from sklearn.linear_model import LogisticRegression
import numpy as np

from src.main import main

'''

'''


def run_logistic_regression():
    ### Retrieve dataset from main ###
    X_train, X_validate, X_test, y_train, y_validate, y_test = main()  # X_test / y_test stay unused until the final model is chosen
