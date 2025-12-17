from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
from sklearn.linear_model import LinearRegression,Lasso,Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler, MinMaxScaler, RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score, KFold, train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import pandas as pd
import numpy as np
import ast

regression_models = ["Linear Regression", "Random Forest", "DecisionTree", "Polynomial", "SVR", "Gradient Boosting", "XGBoost", "Ridge", "Lasso"]

models={
    "Linear Regression": LinearRegression(),
    "Random Forest":RandomForestRegressor(),
    "DecisionTree":DecisionTreeRegressor(), 
    "SVR": SVR(), 
    "Gradient Boosting": GradientBoostingRegressor(), 
    "XGBoost": XGBRegressor(), 
    "Ridge":Ridge(), 
    "Lasso": Lasso()
}

scaler={
    "Min Max Scaler":{"scaler":MinMaxScaler(),"Feature":[]},
    "Standard Scaler":{"scaler":StandardScaler(),"Feature":[]},
    "Robust Scalar":{"scaler":RobustScaler(),"Feature":[]}
}

def feature_eng(df,features_settingse,split,target):
    one_hot_encoding_feature=[]
    for feature,settings in features_settingse.items():
        if settings["type"]=="numerical":
            if settings["nan_values"]>0:
                if settings["remove_nan_val"]:
                    df = df.dropna(subset=[feature])
                else:
                    df[feature] = df[feature].fillna(settings["Replace with"])

            if settings["scaler"] != "None":
                scaler[settings["scaler"]]["Feature"].append(feature)        
        else:
            if settings["nan_values"]>0:
                if settings["remove_nan_val"]:
                    df = df.dropna(subset=[feature])
                else:
                    df[feature] = df[feature].fillna(settings["Replace with"])
            if settings["encoding_type"]=="One Hot Encoding":
                one_hot_encoding_feature.append(feature)
            else:
                try:
                    df[feature] = df[feature].map(ast.literal_eval(settings["Label Encoding"]))
                except Exception as e:
                    print(f"Error: {e}")
    if len(one_hot_encoding_feature)>0:
        df = pd.get_dummies(df, columns=one_hot_encoding_feature, drop_first=True, dtype=int)
    X = df.drop(target, axis=1)
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=split/100, random_state=42)
    print("train_test")
    trained_Scalar={}
    for name,scaler_detail in scaler.items():
        scaling_feature=scaler_detail["Feature"]
        print(name)
        if len(scaling_feature)>0:
            scaling_scaler=scaler_detail["scaler"]
            X_train[scaling_feature]=scaling_scaler.fit_transform(X_train[scaling_feature])
            trained_Scalar[name]={
                "scaler":scaling_scaler,
                "features":scaling_feature
            }
            X_test[scaling_feature]=scaling_scaler.transform(X_test[scaling_feature])
    print("scaling")
    return X_train, X_test, y_train, y_test,trained_Scalar

def regression_report(file_name,df,target,features_settings,models_setting,split,apply_kfold,kfold_num):
    X_train, X_test, y_train, y_test,trained_scaler = feature_eng(df,features_settings,split,target)
    print("returned from feature eng")
    report={
        "MSE":[],
        "R2":[]
        }
    if apply_kfold:
        print("if")
        pass
    else:
        print("else")
        for model_name,setting in models_setting.items():
            if model_name == "Polynomial":
                # Extract parameters for PolynomialFeatures
                poly_params = {}
                lr_params = {}
                
                # Map your UI parameter names to sklearn parameter names
                for param, value in setting.items():
                    if param == "degree":
                        poly_params["degree"] = value
                    elif param == "interaction_only":
                        poly_params["interaction_only"] = value
                    elif param == "include_bias":
                        poly_params["include_bias"] = value
                    elif param == "order":
                        poly_params["order"] = value
                    else:
                        lr_params[param]=value
                    # LinearRegression doesn't have these specific parameters from your UI
                    # But you could map them if needed
                
                # Create LinearRegression (use default or any additional params)
                lr = LinearRegression(**lr_params)
                # If you have LinearRegression specific params in your UI, set them here
                # lr.set_params(**lr_params)
                
                # Create Pipeline
                model = Pipeline([
                    ('poly', PolynomialFeatures(**poly_params)),
                    ('linear', lr)
                ])

            else:
                model=models[model_name]
                model.set_params(**setting)
            model.fit(X_train, y_train)
            y_pred=model.predict(X_test)
            print(model_name)
            mse=mean_squared_error(y_test,y_pred)
            r2=r2_score(y_test,y_pred)
            report["MSE"].append(mse)
            report["R2"].append(r2)

    
    return report

