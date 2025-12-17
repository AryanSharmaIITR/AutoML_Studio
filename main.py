import streamlit as st
import pandas as pd
from matplotlib import pyplot as plt
import seaborn as sns
from classification_model_report import classification_reports
from regression_model_result import regression_report
st.title("Model Comparison Dashboard")

regression_settings = {
    "Linear Regression": {
        "fit_intercept": [True, False],
        "copy_X": [True, False],
        "n_jobs": -1,
        "positive": [False, True]
    },
    "Polynomial": {
        "degree": 2,
        "interaction_only": [False, True],
        "include_bias": [True, False],
        "order": ["C", "F"],
        "fit_intercept": [True, False],
        "copy_X": [True, False],
        "n_jobs": -1,
        "positive": [False, True]
    },
    "SVR": {
        "C": 0.1,
        "kernel": ["linear", "rbf", "poly", "sigmoid"],
        "degree": 2,
        "gamma": ["scale", "auto"],
        "epsilon": 3
    },
    "DecisionTree": {
        "criterion": ["squared_error", "friedman_mse", "absolute_error", "poisson"],
        "splitter": ["best", "random"],
        "max_depth": -1,
        "min_samples_split": 2,
        "min_samples_leaf": 1
    },
    "Random Forest": {  
        "n_estimators": 100,
        "criterion": ["squared_error", "absolute_error", "poisson"],
        "max_depth": -1,
        "min_samples_split": 2,
        "min_samples_leaf": 1,
        "bootstrap": [True, False]
    },
    "Gradient Boosting": {
        "loss": ["squared_error", "absolute_error", "huber", "quantile"],
        "learning_rate": 0.1,
        "n_estimators": 100,
        "max_depth": 3,
        "subsample": 1.0
    },
    "XGBoost": {
        "n_estimators": 100,
        "learning_rate": 0.1,
        "max_depth": 3,
        "subsample": 1.0,
        "colsample_bytree": 0.1
    },
    "Ridge": {
        "alpha": 0.01,
        "fit_intercept": [True, False],
        "solver": ["auto", "svd", "cholesky", "lsqr", "sag", "saga"],
        "tol": 1e-3,
        "positive": [False, True],
        "random_state": 42
    },
    "Lasso": {
        "alpha": 0.01,
        "fit_intercept": [True, False],
        "max_iter": 1000,
        "tol": 1e-3,
        "selection": ["cyclic", "random"],
        "random_state": 42
    }
}

classifier_settings = {
    "Logistic Regression": {
        "penalty": ["l1", "l2"],
        "C": 0.1,
        "solver": ["liblinear", "saga"],
        "max_iter": 100,
        "multi_class": ["auto", "ovr"]
    },
    "SVM": {
        "C": 0.1,
        "kernel": ["linear", "rbf", "poly", "sigmoid"],
        "degree": 2,
        "gamma": ["scale", "auto"],
        "tol": 1e-3
    },
    "DecisionTree": {
        "criterion": ["gini", "entropy", "log_loss"],
        "splitter": ["best", "random"],
        "max_depth": -1,
        "min_samples_split": 2,
        "min_samples_leaf": 1
    },
    "Random Forest": {
        "n_estimators": 100,
        "criterion": ["gini", "entropy", "log_loss"],
        "max_depth": -1,
        "min_samples_split": 2,
        "min_samples_leaf":1,
        "bootstrap": [True, False]
    },
    "Gradient Boosting": {
        "loss": ["log_loss", "exponential"],
        "learning_rate": 0.1,
        "n_estimators": 100,
        "max_depth": 3,
        "subsample": 1.0
    },
    "XGBoost": {
        "n_estimators": 100,
        "learning_rate": 0.1,
        "max_depth": 3,
        "subsample": 1.0,
        "colsample_bytree":1.0
    },
    "K-Nearest Neighbors": {
        "n_neighbors": 5,
        "weights": ["uniform", "distance"],
        "algorithm": ["auto", "ball_tree", "kd_tree"],
        "leaf_size": 20,
        "p": 1
    },
}

supervised_tab, unsupervised_tab = st.tabs(
    ["Supervised Machine Learning", "Unsupervised Machine Learning"]
)

with supervised_tab:
    st.subheader("Supervised Machine Learning")

    csv_file = st.file_uploader(
        "Upload CSV File",
        type=["csv", "xlsx"],
        key="dataset_For_Supervised_Learning"
    )

    if csv_file is not None:
        if csv_file.name.endswith(".csv"):
            df = pd.read_csv(csv_file)
        else:
            df = pd.read_excel(csv_file)
        st.caption(f"Dataset contains {df.shape[0]} rows and {df.shape[1]} columns")
        st.dataframe(df.head())

        target = st.selectbox(
            "Select Target Variable to Predict",
            df.columns,
            key="sup_target"
        )
        split_cols=st.columns(2)
        with split_cols[0]:
            split_num = st.number_input("Test Data Size (Percent)", min_value=10, max_value=40, value=20)
        
        regression = df[target].dtype != "object"
        if not regression:
            with split_cols[1]:
                stratify =st.selectbox("Apply Stratify On Target",[False,True],key="stratify_key")
        features = [col for col in df.columns if col != target]

        st.subheader("Select Input Features")

        selected_features = {}

        cols = st.columns(4)
        for i, feature in enumerate(features):
            with cols[i % 4]:
                selected_features[feature] = st.checkbox(
                    feature,
                    value=True,
                    key=f"sup_feature_{feature}"
                )

        st.subheader("Select Models to Train and Test")
        regression_models = ["Linear Regression", "Random Forest", "DecisionTree", "Polynomial", "SVR", "Gradient Boosting", "XGBoost", "Ridge", "Lasso"]
        classification_models = ["Logistic Regression", "Random Forest", "DecisionTree", "SVM", "XGBoost", "Gradient Boosting", "K-Nearest Neighbors"]
        selected_models = {}
        second_cols = st.columns(4)
        if regression:
            for i, model in enumerate(regression_models):
                with second_cols[i % 4]:
                    selected_models[model] = st.checkbox(
                        model,
                        value=False,
                        key=f"sup_{model}"
                    )
        else:
            for i, model in enumerate(classification_models):
                with second_cols[i % 4]:
                    selected_models[model] = st.checkbox(
                        model,
                        value=False,
                        key=f"sup_{model}"
                    )
        k_cols=st.columns(2)
        with k_cols[0]:
            apply_k_fold = st.toggle("Apply K Fold ", key="sup_kfold_toggle")
        with k_cols[1]:
            k_fold = st.number_input("K-Fold", min_value=1, value=5, max_value=10, step=1, key="sup_kfold") if apply_k_fold else 0
        
        # Initialize session state for result_report
        if "result_report" not in st.session_state:
            st.session_state.result_report = None
        if "complete_report" not in st.session_state:
            st.session_state.complete_report=None
        # Initialize session state
        if "continous_on_for_feature_engineering" not in st.session_state:
            st.session_state.continous_on_for_feature_engineering = False

        if "submit_label" not in st.session_state:
            st.session_state.submit_label = "Submit Feature And Model And Start Feature Engineering"

        if "enc" not in st.session_state:
            st.session_state.enc = {}

        if "selected_model_list" not in st.session_state:
            st.session_state.selected_model_list = []
        # Button
        submit_btn = st.button(st.session_state.submit_label)

        # Handle first click - show feature engineering
        if submit_btn and st.session_state.submit_label == "Submit Feature And Model And Start Feature Engineering":
            st.session_state.continous_on_for_feature_engineering = True
            st.session_state.submit_label = "Start Training Models"
            st.rerun()

        # Show feature engineering and model settings tabs
        if st.session_state.continous_on_for_feature_engineering:
            selected_features_list = [
                feature for feature, selected in selected_features.items() if selected
            ]

            selected_models_list = [
                model for model, selected in selected_models.items() if selected
            ]

            result, graph, feature_engineering_tab, model_setting_tab = st.tabs(
                ["Result", "Graph", "Feature Engineering", "Model Setting"]
            )

            with feature_engineering_tab:
                features_settings = {}
                for feature in selected_features_list:
                    st.header(feature)
                    features_settings[feature] = {}
                    setting_of_feature = features_settings[feature]
                    
                    if df[feature].dtype != "object":
                        setting_of_feature["type"] = "numerical"
                        st.write(f"Range: {df[feature].max() - df[feature].min()}")
                        st.write(f"Max: {df[feature].max()} | Min: {df[feature].min()}")
                        st.write(f"Average: {df[feature].mean():.2f}    Median: {df[feature].median():.2f}  Mode: {df[feature].mode()[0]}")
                        setting_of_feature["nan_values"] = df[feature].isna().sum()
                        if df[feature].isna().sum() > 0:
                            nan_cols = st.columns(3)

                            with nan_cols[0]:
                                st.write(f"Contains {df[feature].isna().sum()} NaN values")

                            with nan_cols[1]:
                                setting_of_feature["remove_nan_val"] = st.toggle(
                                    f"Remove NaN ({feature})",
                                    key=f"remove_nan_{feature}"
                                )

                            if not setting_of_feature["remove_nan_val"]:
                                with nan_cols[2]:
                                    setting_of_feature["Replace with"] = st.number_input(
                                        "Replace with",
                                        value=df[feature].mean(),
                                        min_value=df[feature].min(),
                                        max_value=df[feature].max(),
                                        key=f"replace_nan_{feature}"
                                    )
                        
                        setting_of_feature["scaler"] = st.selectbox(
                            "Apply Scaler",
                            ["None", "Min Max Scaler", "Standard Scaler", "Robust Scalar"],
                            index=0,
                            key=f"scaler_{feature}"
                        )
                    else:
                        setting_of_feature["type"] = "categorical"
                        st.write(df[feature].value_counts())
                        setting_of_feature["nan_values"] = df[feature].isna().sum()
                        if df[feature].isna().sum() > 0:
                            nan_cols = st.columns(3)

                            with nan_cols[0]:
                                st.write(f"Contains {df[feature].isna().sum()} NaN values")

                            with nan_cols[1]:
                                setting_of_feature["remove_nan_val"] = st.toggle(
                                    f"Remove NaN ({feature})",
                                    key=f"remove_nan_{feature}"
                                )

                            if not setting_of_feature["remove_nan_val"]:
                                with nan_cols[2]:
                                    setting_of_feature["Replace with"] = st.selectbox(
                                        "Replace with",
                                        df[feature].value_counts().index,
                                        key=f"replace_nan_{feature}"
                                    )
                        
                        third_cols = st.columns(2)
                        with third_cols[0]:
                            setting_of_feature["encoding_type"] = st.selectbox(
                                "Apply Encoding",
                                ["One Hot Encoding", "Label Encoding"],
                                index=0,
                                key=f"encoding_{feature}"
                            )
                        with third_cols[1]:
                            if setting_of_feature["encoding_type"] == "Label Encoding":
                                label_encoding = {}
                                for i, category in enumerate(df[feature].value_counts().index):
                                    label_encoding[category] = i
                                setting_of_feature["Label Encoding"] = st.text_input(
                                    "Provide Your label Encoding or By default it is:",
                                    value=str(label_encoding),
                                    key=f"label_encoding_{feature}"
                                )

            with model_setting_tab:
                selected_model_settings = {}
                    
                for model in selected_models_list:
                    st.subheader(model)
                    
                    if regression:
                        param_space = regression_settings[model]
                    else:
                        param_space = classifier_settings[model]

                    selected_model_settings[model] = {}
                    
                        # Convert param_space items to list for easier iteration
                    param_items = list(param_space.items())
                        
                        # Group parameters into chunks of 3
                    for chunk_start in range(0, len(param_items), 3):
                            # Create a new row of 3 columns for each chunk
                        cols = st.columns(3)
                            
                            # Process up to 3 parameters in this row
                        for col_idx in range(3):
                            param_idx = chunk_start + col_idx
                            
                                # Check if there are still parameters to display
                            if param_idx < len(param_items):
                                param, values = param_items[param_idx]
                                    
                                with cols[col_idx]:
                                    unique_key = f"sup_{model}_{param}_{param_idx}"
                                        
                                    if isinstance(values, list):
                                        selected_model_settings[model][param] = st.selectbox(
                                        label=param,
                                            options=values,
                                            key=unique_key
                                        )
                                    elif isinstance(values, int):
                                        selected_model_settings[model][param] = st.number_input(
                                            label=param,
                                            value=values,
                                            step=1,
                                            key=unique_key
                                        )
                                    elif isinstance(values, float):
                                        selected_model_settings[model][param] = st.number_input(
                                            label=param,
                                            value=values,
                                            step=0.01,
                                            key=unique_key
                                        )
                                    else:
                                        st.text(f"{param}: {values}")
                    st.markdown("---")  # Add a separator between models
            # Handle second click - start training
            if submit_btn and st.session_state.submit_label == "Start Training Models":
                # Store the settings in session state for reference
                st.session_state.selected_model_settings = selected_model_settings
                st.session_state.features_settings = features_settings
                st.session_state.selected_model_list=selected_models_list
                sl=[target]
                for f in selected_features_list:
                    sl.append(f)
                # Run the model training
                try:
                    
                    if regression:
                        result_report = regression_report(csv_file.name,df[sl], target, features_settings, selected_model_settings, split_num, apply_k_fold, k_fold,stratify)
                    else:
                        result_report,complete_report,enc = classification_reports(csv_file.name,df[sl], target, features_settings, selected_model_settings, split_num, apply_k_fold, k_fold,stratify)
                    
                    # Store the result in session state
                    st.session_state.result_report = result_report
                    st.session_state.complete_report=complete_report
                    st.session_state.enc=enc
                    st.success("Model training completed successfully!")
                except Exception as e:
                    st.error(f"Error during model training: {e}")
                    st.session_state.result_report = None
                
 
                

            # Display results in the result tab
            with result:
                if st.session_state.result_report is not None:
                    if regression:
                        result_df = pd.DataFrame({
                            "Models": st.session_state.selected_model_list,
                            "MSE": st.session_state.result_report["MSE"],
                            "R2 Score":st.session_state.result_report["R2"]
                        })
                    else:
                        data=[]
                        complete_report_result=st.session_state.complete_report
                        enc = dict(st.session_state.enc.items())
                        for model_name, classification_report in complete_report_result.items():
                            row={}
                            row["Model"]=model_name
                            row["Accuracy"]=classification_report["accuracy"]
                            row["Macro Avg Precision"]=classification_report["macro avg"]["precision"]
                            row["Macro Avg Recall"]=classification_report["macro avg"]["recall"]
                            row["Macro Avg F1-Score"] = classification_report["macro avg"]["f1-score"]
                            row["Weighted Avg Precision"] = classification_report["weighted avg"]["precision"]
                            row["Weighted Avg Recall"] = classification_report["weighted avg"]["recall"]
                            row["Weighted Avg F1 score"] = classification_report["weighted avg"]["f1-score"]
                            for ct in classification_report.keys():
                                if ct in ["macro avg", "weighted avg", "accuracy"]:
                                    continue
                                else:
                                    row[f"Precision of Class {enc[int(ct)]}"] = classification_report[ct]["precision"]
                                    row[f"Recall of Class {enc[int(ct)]}"] = classification_report[ct]["recall"]
                                    row[f"F1 Score of Class {enc[int(ct)]}"] = classification_report[ct]["f1-score"]    
                            data.append(row)
                        result_df=pd.DataFrame(data)
                        metrics=[col for col in result_df.columns.tolist() if col != "Model"]
                        selected_metrics=st.multiselect("Select Metrics", metrics, key="metric_result",default=["Accuracy","Macro Avg F1-Score","Macro Avg Recall","Macro Avg Precision"])
                        list_of_metr=["Model"]
                        for m in selected_metrics:
                            list_of_metr.append(m)
                        result_df=result_df[list_of_metr]
                    st.dataframe(result_df)
                    
                    # You can also add download button for results
                    csv = result_df.to_csv(index=False)
                    st.download_button(
                        label="Download Results as CSV",
                        data=csv,
                        file_name="model_results.csv",
                        mime="text/csv"
                    )
                else:
                    st.info("Train the models first to see results here.")
            
            with graph:
                if st.session_state.result_report is not None:
                    complete_report = st.session_state.complete_report
                    data = []
                    # FIX: Convert dict_items to dict
                    enc = dict(st.session_state.enc.items())
                    cls = set()
                    st.subheader("Model Performance Report")
                    for model_name, classification_report in complete_report.items():
                        row = {}
                        row["Model"] = model_name
                        row["accuracy"] = classification_report["accuracy"]
                        row["macro avg precision"] = classification_report["macro avg"]["precision"]
                        row["macro avg recall"] = classification_report["macro avg"]["recall"]
                        row["macro avg f1 score"] = classification_report["macro avg"]["f1-score"]
                        row["weighted avg precision"] = classification_report["weighted avg"]["precision"]
                        row["weighted avg recall"] = classification_report["weighted avg"]["recall"]
                        row["weighted avg f1 score"] = classification_report["weighted avg"]["f1-score"]
                        
                        for ct in classification_report.keys():
                            if ct in ["macro avg", "weighted avg", "accuracy"]:
                                continue
                            else:
                                cls.add(ct)
                                row[f"Precision of Class {enc[int(ct)]}"] = classification_report[ct]["precision"]
                                row[f"Recall of Class {enc[int(ct)]}"] = classification_report[ct]["recall"]
                                row[f"F1 Score of Class {enc[int(ct)]}"] = classification_report[ct]["f1-score"]
                                
                        data.append(row)
                    
                    df_c = pd.DataFrame(data)
                    metric_options = [col for col in df_c.columns.tolist() if col != "Model"]
                        # FIX: Use multiselect instead of select
                    Metrics = st.multiselect("Select Metrics", metric_options, key="metric_graph")
        
        # Only plot if metrics are selected
                    if Metrics:
                        fig, ax = plt.subplots(figsize=(10, 6))
                        
                        for metric in Metrics:
                            ax.plot(df_c["Model"], df_c[metric], marker="o", label=metric, linewidth=2)

                        ax.set_xlabel("Model", fontsize=12)
                        ax.set_ylabel("Score", fontsize=12)
                        ax.set_title("Model Performance Metrics", fontsize=14, fontweight='bold')
                        ax.legend()
                        ax.grid(True, alpha=0.3)
                        plt.xticks(rotation=45)
                        plt.tight_layout()

                        st.pyplot(fig)
                    else:
                        st.info("Select at least one metric to display the plot.")

                else:
                    st.info("Train the models first to see results here.")
                    

with unsupervised_tab:
    st.subheader("UNSupervised Machine Learning")
    csv_file = st.file_uploader(
        "Upload CSV File",
        type=["csv", "xlsx"],
        key="dataset_For_UnSupervised_Learning"
    )
    if csv_file is not None:
        if csv_file.name.endswith(".csv"):
            df = pd.read_csv(csv_file)
        else:
            df = pd.read_excel(csv_file)
        st.caption(f"Dataset contains {df.shape[0]} rows and {df.shape[1]} columns")
        st.dataframe(df.head())
        col1, col2 = st.columns(2)
        with col1:
            x_axis_feature = st.selectbox("Select X axis Feature", df.columns.tolist(), key="unsup_x")
        with col2:
            y_axis_feature = st.selectbox("Select Y axis Feature", df.columns.tolist(), key="unsup_y")
        plt.figure(figsize=(6, 6))
        sns.scatterplot(df, x=x_axis_feature, y=y_axis_feature)
        plt.title(f'Distribution: {x_axis_feature} vs {y_axis_feature}')
        plt.xlabel(x_axis_feature)
        plt.ylabel(y_axis_feature)
        st.pyplot(plt.gcf())
        selected_models = {}
        cols = st.columns(4)
        unsupervised_names = ["K Mean Cluster","Agglomerative Clustering","DBSCAN","GMM"]
        for i, mk in enumerate(unsupervised_names):
            with cols[i]:
                selected_models[mk]=st.checkbox(mk, key=f"Unsuperived_{mk}")
        