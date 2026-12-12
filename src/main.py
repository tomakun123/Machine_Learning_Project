from yahooFinance import download_data
from featureCreation import feature_creation
from dataPreprocessing import preprocessing

def main():

    download_data() # retrieves data from Yahoo Finance and saves as CSV files in /Datasets

    df = feature_creation() # Create features based on CSV files downlaoded in /Datasets and output Model_Dataset.csv
    print("df", df.head())

    '''
    Preprocess data (data_preprocess.py) --> returns split data with following changes:
        1. Check for missing values and data types of each column
        2. Log transformations (log(x): Rel_Volume, VIX_Level, 20D_Volatility; log1p(x): VIX_1D_Change (can be negative)) --> found from feature distributions
        3. Split data into train (2024 > year), validation (2024), testing (2025 <= year)
        4. clip with train bounds (cap on extreme values so it doesn't blow up data) --> found from feature distributions
        5. Standardize data into mean=0, SD=1 to ensure features stand equally, and one doesn't blow up the data
    '''
    X_train, X_validate, X_test, y_train, y_validate, y_test = preprocessing(df)

    # Section D: train models (done in the notebook, using the splits returned here)
    return X_train, X_validate, X_test, y_train, y_validate, y_test


if __name__ == "__main__":
    import pandas as pd
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    from logisticRegression import run_logistic_regression
    from svm import run_svm
    from NN import run_nn
    from plotting import plot_accuracy_vs_regularization, plot_model_comparison, plot_confusion_matrix
    '''
    Runs the whole project in order:
        1. Build and preprocess the data ONCE --> every model uses the exact same splits
        2. Section D: train every model (each returns its results table)
        3. Section E / F: plots from plotting.py
    '''

    # validation accuracy of always guessing up (base model)
    X_train, X_validate, X_test, y_train, y_validate, y_test = main()
    baseline = y_validate.mean()

    ### Section D: models ###
    logreg_results = run_logistic_regression(X_train, y_train, X_validate, y_validate)
    svm_results = run_svm(X_train, y_train, X_validate, y_validate)
    nn_results = run_nn(X_train, y_train, X_validate, y_validate)

    ### Section E: accuracy vs regularization, one figure per model ###
    plot_accuracy_vs_regularization(logreg_results, baseline) # logistic regression
    plot_accuracy_vs_regularization(svm_results, baseline) # SVM
    plot_accuracy_vs_regularization(nn_results, baseline) # neural network

    ### Section F: compare every model in one chart ###
    all_results = pd.concat([
        logreg_results, 
        svm_results,
        nn_results
        ], ignore_index=True)  # add mlp_results here later
    plot_model_comparison(all_results, baseline)

    ### Section F: final model (best validation accuracy of all 72) --> test set used ONCE, here ###
    final_model = make_pipeline(PCA(n_components=0.95), LogisticRegression(C=0.1, max_iter=5000))
    final_model.fit(X_train, y_train)
    plot_confusion_matrix(y_test, final_model.predict(X_test),
                          title="Final model on the test set (2025 onward)",
                          filename="final_model_confusion_matrix.png")