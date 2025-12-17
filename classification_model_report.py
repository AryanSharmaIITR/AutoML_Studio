from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
import pandas as pd
import numpy as np
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.neighbors import KNeighborsClassifier
import ast
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, accuracy_score, recall_score, f1_score, roc_curve, auc, confusion_matrix

classification_models = ["Logistic Regression", "Random Forest", "DecisionTree", "SVM", "XGBoost", "Gradient Boosting", "K-Nearest Neighbors"]

models={
    "Logistic Regression": LogisticRegression(),
    "Random Forest":RandomForestClassifier(),
    "DecisionTree":DecisionTreeClassifier(), 
    "SVM": SVC(), 
    "Gradient Boosting": GradientBoostingClassifier(), 
    "XGBoost": XGBClassifier(), 
    "K-Nearest Neighbors":KNeighborsClassifier()
}



def feature_eng(df, features_settings, split, target,stratify):  # Fixed parameter name
    scaler = {
    "Min Max Scaler": {"scaler": MinMaxScaler(), "Feature": []},
    "Standard Scaler": {"scaler": StandardScaler(), "Feature": []},
    "Robust Scaler": {"scaler": RobustScaler(), "Feature": []}  # Fixed typo: "Scalar" → "Scaler"
    }
    df = df.copy()  # Avoid modifying original dataframe
    one_hot_encoding_feature = []
    enc={}
    for i,val in enumerate(df[target].value_counts().index):
        enc[val]=i
    df[target]=df[target].map(enc)
    # Reset scaler features list to avoid accumulation on multiple calls
    for scaler_info in scaler.values():
        scaler_info["Feature"] = []
    
    for feature, settings in features_settings.items():  # Fixed parameter name
        if settings["type"] == "numerical":
            if settings["nan_values"] > 0:
                if settings["remove_nan_val"]:
                    df = df.dropna(subset=[feature])
                else:
                    df[feature] = df[feature].fillna(settings["Replace with"])

            if settings["scaler"] != "None":
                scaler[settings["scaler"]]["Feature"].append(feature)        
        else:
            if settings["nan_values"] > 0:
                if settings["remove_nan_val"]:
                    df = df.dropna(subset=[feature])
                else:
                    df[feature] = df[feature].fillna(settings["Replace with"])
            
            if settings["encoding_type"] == "One Hot Encoding":
                one_hot_encoding_feature.append(feature)
            else:
                try:
                    df[feature] = df[feature].map(ast.literal_eval(settings["Label Encoding"]))
                except Exception as e:
                    print(f"Error mapping feature '{feature}': {e}")
    
    # Apply one-hot encoding
    if one_hot_encoding_feature:
        df = pd.get_dummies(df, columns=one_hot_encoding_feature, drop_first=True, dtype=int)
    
    # Split features and target
    X = df.drop(target, axis=1)
    y = df[target]
    
    # Train-test split
    if stratify:
        X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=split/100, random_state=42,stratify=y
            )
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=split/100, random_state=42
        )
    # Apply scaling
    trained_Scalar={}
    for scaler_name, scaler_detail in scaler.items():
        scaling_features = scaler_detail["Feature"]
        
        if scaling_features: 
            scaling_scaler = scaler_detail["scaler"] # Only scale if there are features
            X_train[scaling_features] = scaling_scaler.fit_transform(X_train[scaling_features])
            X_test[scaling_features] = scaling_scaler.transform(X_test[scaling_features])
            trained_Scalar[scaler_name]={
                "scaler":scaling_scaler,
                "features":scaling_features
            }
    
    return X_train, X_test, y_train, y_test,enc

def classification_reports(file_name,df,target,features_settings,models_setting,split,apply_kfold,kfold_num,stratify):
    X_train, X_test, y_train, y_test,enc = feature_eng(df,features_settings,split,target,stratify)
    report={
        "Accuracy":[],
        "Recall":[],
        "Precision":[],
        "F1 Score": []
        }
    complete_report={}
    if apply_kfold:
        pass
    else:
        for model_name,setting in models_setting.items():
            model=models[model_name]
            model.set_params(**setting)
            model.fit(X_train,y_train)
            y_pred=model.predict(X_test)
            a=accuracy_score(y_test,y_pred)
            r=recall_score(y_test,y_pred,average='macro')
            p=precision_score(y_test,y_pred,average='macro')
            f1=f1_score(y_test,y_pred,average='macro')
            report["Accuracy"].append(a)
            report["Recall"].append(r)
            report["Precision"].append(p)
            report["F1 Score"].append(f1)
            classification_ro=classification_report(y_test,y_pred,output_dict=True)
            complete_report[model_name]=classification_ro
    enc_rev = {v: k for k, v in enc.items()}
    return report,complete_report,enc_rev
