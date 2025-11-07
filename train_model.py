import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
import joblib

def train_and_save_model():
    """
    This function loads, cleans, and prepares the kidney disease dataset,
    then trains a more robust XGBoost model and saves both the model and the scaler.
    """
    print("Step 1: Loading the dataset...")
    try:
        data = pd.read_csv('kidney_disease.csv')
        print("Dataset loaded successfully.")
    except FileNotFoundError:
        print("\nERROR: 'kidney_disease.csv' not found.")
        print("Please download the dataset from: https://www.kaggle.com/datasets/mansoordaku/ckdisease")
        return

    print("Step 2: Performing robust data cleaning...")
    # Drop the 'id' column as it's not a useful feature
    data.drop('id', axis=1, inplace=True)

    # Correct specific known data entry errors
    data['pcv'] = data['pcv'].replace({'\t?': np.nan, '\t43': '43'}).astype(float)
    data['wc'] = data['wc'].replace({'\t?': np.nan, '\t6200': '6200', '\t8400': '8400'}).astype(float)
    data['rc'] = data['rc'].replace({'\t?': np.nan}).astype(float)
    data['dm'] = data['dm'].replace({'\tno': 'no', ' yes': 'yes', '\tyes': 'yes'})
    data['cad'] = data['cad'].replace({'\tno': 'no'})
    data['classification'] = data['classification'].replace({'ckd\t': 'ckd'})
    
    # Impute missing numerical values with the median (more robust to outliers than mean)
    numerical_cols = data.select_dtypes(include=np.number).columns
    for col in numerical_cols:
        data[col].fillna(data[col].median(), inplace=True)

    # Impute missing categorical values with the mode (most frequent value)
    categorical_cols = data.select_dtypes(include='object').columns
    for col in categorical_cols:
        # Exclude the target column from this type of imputation
        if col != 'classification':
            data[col].fillna(data[col].mode()[0], inplace=True)

    # Convert all categorical columns to numerical codes
    for col in categorical_cols:
         if col != 'classification':
            data[col] = data[col].astype('category').cat.codes
            
    # Map the target 'classification' column (ckd=1, notckd=0)
    data['classification'] = data['classification'].map({'ckd': 1, 'notckd': 0})
    
    # Define features (X) and target (y)
    X = data.drop('classification', axis=1)
    y = data['classification']

    print("Step 3: Splitting data and creating the scaler...")
    # Use stratified split to maintain class balance in train/test sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Create the scaler and fit it ONLY on the training data to prevent data leakage
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    joblib.dump(scaler, 'scaler.pkl')
    print("-> 'scaler.pkl' saved successfully.")
    
    print("Step 4: Training the new, tuned model...")
    # Initialize a slightly regularized XGBoost model to prevent overfitting
    model = XGBClassifier(
        use_label_encoder=False, 
        eval_metric='logloss',
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )
    
    model.fit(X_train_scaled, y_train)
    print("Model training complete.")

    print("Step 5: Saving the new model...")
    joblib.dump(model, 'new_model.pkl')
    print("-> 'new_model.pkl' saved successfully.")
    print("\nTraining complete! You can now run the main web application.")

if __name__ == '__main__':
    train_and_save_model()

