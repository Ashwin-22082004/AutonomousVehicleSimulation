import os
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV
from config import my_config
from xgboost import XGBRegressor
from scipy.stats import uniform as sp_uniform
from dataprocess import Textprocess
import matplotlib.pyplot as plt
import pickle

if __name__ == "__main__":
    # Load and preprocess the data
    T = Textprocess()
    tr_x, tr_y, te_x, te_y = T.getData()
    
    # Initialize the XGBRegressor model
    model = XGBRegressor(n_jobs=-1)
    
    # Define the parameter grid for hyperparameter tuning
    param_dist = {
        "learning_rate": [1E-1, 1E-2, 1E-3, 1E-4, 1E-5],  # Learning rates to test
        "n_estimators": [100, 500, 1000],  # Number of boosting rounds to test
        "max_depth": [5, 10, 20],  # Maximum depth of the trees to test
        "reg_lambda": sp_uniform(0.1, 5.0)  # Regularization parameter for L2 regularization
    }
    
    n_iter_search = 256  # Number of parameter settings to sample
    random_search = RandomizedSearchCV(
        model,
        param_distributions=param_dist,
        scoring='r2',  # Evaluation metric
        n_iter=n_iter_search,
        cv=5  # Number of cross-validation folds
    )
    
    # Perform the randomized search
    sresult = random_search.fit(tr_x, tr_y)
    print("Finish hyperparameter search")
    print(sresult)
    
    # Extract and save the best parameters
    param = {
        "learning_rate": sresult.best_params_["learning_rate"],
        "n_estimators": sresult.best_params_["n_estimators"],
        "max_depth": sresult.best_params_["max_depth"],
        "reg_lambda": sresult.best_params_["reg_lambda"]
    }
    with open("parameters_jerk.txt", "w", encoding="utf-8") as f:
        f.write(str(param))
    
    # Initialize the model with the best parameters
    model = XGBRegressor(
        learning_rate=sresult.best_params_["learning_rate"],
        max_depth=sresult.best_params_["max_depth"],
        n_estimators=sresult.best_params_["n_estimators"],
        reg_lambda=sresult.best_params_["reg_lambda"],
        n_jobs=-1
    )
    
    # Train the model with the best parameters
    model.fit(tr_x, tr_y)
    
    # Evaluate the model on the test set
    print("Model R^2 score on test data:", model.score(te_x, te_y))
    
    # Predict on the test set
    res = model.predict(te_x)
    
    # Save the trained model to a file
    model.save_model('./model/xgboost_jerk.json')
    
    # Prepare the results for output
    result = []
    for i in range(len(te_y)):
        result.append([te_y[i], res[i]])
    
    # Save the predictions to a CSV file
    result = pd.DataFrame(result)
    result.to_csv("./result/predict_jerk.csv", header=False, index=False, encoding="utf-8")
