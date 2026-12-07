import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import seaborn as sns
import matplotlib.pyplot as plt

pd.set_option('display.max_columns', None) # avoids cutting columns off early when printing
pd.set_option('display.width', 200) # sets character limit to 200 on wideness when printing

# Datasets/ lives in the project root, one level above src/
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Datasets")

'''
Site I used for reference: https://www.geeksforgeeks.org/data-analysis/data-preprocessing-machine-learning-python/
'''

def split_data(df, validate_year = 2024, test_year=2025):
    df = df.sort_index()  # Ensure the DataFrame is sorted by date
    
    train_df = df[ df.index.year < validate_year ] 
    validate_df = df[ df.index.year == validate_year]
    test_df = df[ df.index.year >= test_year ] 

    # Ranges (report it in the write-up)
    print(f"Train: {train_df.index.min().date()} to {train_df.index.max().date()} ({len(train_df)} rows)")
    print(f"Validate: {validate_df.index.min().date()} to {validate_df.index.max().date()} ({len(validate_df)} rows)")
    print(f"Test:  {test_df.index.min().date()} to {test_df.index.max().date()} ({len(test_df)} rows)")

    return train_df, validate_df, test_df


def preprocessing(dfo): # df is the dataset created in featureCreation.py
    '''
    The idea is:
    1. Check for missing values and data types of each column
    2. Log transformations (log(x): Rel_Volume, VIX_Level, 20D_Volatility; log1p(x): VIX_1D_Change (can be negative)) --> found from feature distributions
    3. Split data into train (2024 > year), validation (2024), testing (2025 <= year)
    4. clip with train bounds (cap on extreme values so it doesn't blow up data) --> found from feature distributions
    5. Standardize data into mean=0, SD=1 to ensure features stand equally, and one doesn't blow up the data
    '''
    print(dfo.info()) # count of non-null entries and data type of each column.
    print("--------------------------------")
    print(dfo.isnull().sum()) # Returns the number of missing values per column.
    print("--------------------------------")
    # df.describe(): Computes count, mean, std deviation, min/max and quartiles for numerical columns.
    print(dfo.describe())

    # features in README as well
    features = [
        '1D_Return', '5D_Return', '20D_Return', 
        '20D_Volatility', 'Dist_50D_MA', 
        'Up_Day_Streak', 'Overnight_Gap', 
        'RSI', 'Rel_Volume', 'QQQ_1D_Return', 
        'VIX_Level', 'VIX_1D_Change', 
        'SMH_1D_Return'
        ]

    '''
    Log transformations on Rel_Volume, VIX_Level, 20D_Volatility, VIX_1D_Change
    '''
    df = dfo.copy() # copy so we don't modify original data
    for c in ['Rel_Volume', 'VIX_Level', '20D_Volatility']:
        df[c] = np.log(df[c])
    df['VIX_1D_Change'] = np.log1p(df['VIX_1D_Change'])

    ### Splitting data into train, validate, test ###
    train_df, validate_df, test_df = split_data(df, 2024, 2025)
    # seperating features from target since we dont want to clip or standardize the target
    X_train,    y_train    = train_df[features],    train_df['Target']
    X_validate, y_validate = validate_df[features], validate_df['Target']
    X_test,     y_test     = test_df[features],     test_df['Target']

    #################################################

    '''
    clipping training bounds
    --> Clip on training data only, apply rules to train, validation, and test to avoid data leakage
    '''
    lo = X_train.quantile(0.01) # 1st percentile
    hi = X_train.quantile(0.99) # 99th percentile
    
    lo['Up_Day_Streak'], hi['Up_Day_Streak'] = -5, 5 # +-5 streak rule to not blow up data
    
    X_train = X_train.clip(lo, hi, axis=1) # axis=1 --> columns, since we apply clippings to features, not rows
    X_validate = X_validate.clip(lo, hi, axis=1)
    X_test = X_test.clip(lo, hi, axis=1)

    '''
    Standardization of data --> mean = 0, standard deviation = 1 for all features
     - allows each feature to be in similar ranges, 
    '''
    scaler = StandardScaler() # empty scalar, using fit_transform to populate it
    # StandardScaler returns NumPy arrays, which drop the column names and dates so we wrap it in a DataFrame
    X_train    = pd.DataFrame(scaler.fit_transform(X_train), columns=features, index=X_train.index) # fit_transform --> compute each feature's mean and standard deviation from given data and store it
    X_validate = pd.DataFrame(scaler.transform(X_validate),  columns=features, index=X_validate.index) # transform --> apply stored mean and std to convert data with z = (x − mean) / std 
    X_test     = pd.DataFrame(scaler.transform(X_test),      columns=features, index=X_test.index)

    
    # save the post-processed data for inspection only (the models use the returned variables)
    processed = pd.concat([
        X_train.assign(Target=y_train, Split="train"),
        X_validate.assign(Target=y_validate, Split="validate"),
        X_test.assign(Target=y_test, Split="test"),
    ])
    processed.to_csv(os.path.join(DATA_DIR, "Preprocessed_Dataset.csv"))

    print("Preprocessed dataset (first rows):\n", processed.head())
    print("X_train summary (should be mean 0, std 1):\n", X_train.describe())

    return X_train, X_validate, X_test, y_train, y_validate, y_test