import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# ============================================================
# CREATE OUTPUT FOLDERS
# ============================================================

os.makedirs("output", exist_ok=True)
os.makedirs("models", exist_ok=True)


# ============================================================
# PART 1: LOAD DATA
# ============================================================

def load_data(filename="diabetes.csv"):

    columns = [
        "Pregnancies",
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI",
        "DiabetesPedigreeFunction",
        "Age",
        "Outcome"
    ]

    df = pd.read_csv(
        filename,
        header=None,
        names=columns
    )

    return df


# ============================================================
# PART 2: CLEAN DATA
# ============================================================

def clean_data(df):

    print("\nCleaning dataset...")

    print("\nMissing values before cleaning:")
    print(df.isnull().sum())

    # Replace impossible zero values with NaN
    zero_columns = [
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI"
    ]

    for column in zero_columns:
        df[column] = df[column].replace(0, np.nan)

    # Fill missing values with median
    for column in zero_columns:
        df[column] = df[column].fillna(df[column].median())

    # Remove duplicate rows
    duplicates = df.duplicated().sum()

    print("\nDuplicate rows:", duplicates)

    df = df.drop_duplicates()

    print("\nMissing values after cleaning:")
    print(df.isnull().sum())

    return df


# ============================================================
# PART 3: EDA GRAPHS
# ============================================================

def create_eda_graphs(df):

    print("\nCreating EDA graphs...")

    # --------------------------------
    # Glucose Histogram
    # --------------------------------

    plt.figure(figsize=(8, 5))

    plt.hist(df["Glucose"], bins=20)

    plt.title("Glucose Distribution")
    plt.xlabel("Glucose")
    plt.ylabel("Frequency")

    plt.tight_layout()

    plt.savefig("output/glucose_distribution.png")

    plt.close()


    # --------------------------------
    # BMI Histogram
    # --------------------------------

    plt.figure(figsize=(8, 5))

    plt.hist(df["BMI"], bins=20)

    plt.title("BMI Distribution")
    plt.xlabel("BMI")
    plt.ylabel("Frequency")

    plt.tight_layout()

    plt.savefig("output/bmi_distribution.png")

    plt.close()


    # --------------------------------
    # Outcome Bar Chart
    # --------------------------------

    plt.figure(figsize=(7, 5))

    df["Outcome"].value_counts().sort_index().plot(
        kind="bar"
    )

    plt.title("Diabetes Outcome Distribution")
    plt.xlabel("Outcome")
    plt.ylabel("Number of Patients")

    plt.xticks(
        [0, 1],
        ["Not Diabetic", "Diabetic"],
        rotation=0
    )

    plt.tight_layout()

    plt.savefig("output/outcome_distribution.png")

    plt.close()


    # --------------------------------
    # Scatter Plot
    # --------------------------------

    plt.figure(figsize=(8, 5))

    plt.scatter(
        df["Glucose"],
        df["BMI"],
        c=df["Outcome"],
        alpha=0.6
    )

    plt.title("Glucose vs BMI")
    plt.xlabel("Glucose")
    plt.ylabel("BMI")

    plt.tight_layout()

    plt.savefig("output/glucose_vs_bmi.png")

    plt.close()


    # --------------------------------
    # Correlation Heatmap
    # --------------------------------

    correlation = df.corr(numeric_only=True)

    plt.figure(figsize=(10, 8))

    plt.imshow(
        correlation,
        cmap="coolwarm",
        interpolation="nearest"
    )

    plt.colorbar()

    plt.xticks(
        range(len(correlation.columns)),
        correlation.columns,
        rotation=90
    )

    plt.yticks(
        range(len(correlation.columns)),
        correlation.columns
    )

    plt.title("Correlation Heatmap")

    plt.tight_layout()

    plt.savefig("output/correlation_heatmap.png")

    plt.close()

    print("EDA graphs created successfully.")


# ============================================================
# PART 4: SPLIT DATA
# ============================================================

def split_data(df):

    X = df.drop("Outcome", axis=1)

    y = df["Outcome"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    return X_train, X_test, y_train, y_test


# ============================================================
# PART 5: TRAIN MODELS
# ============================================================

def train_model(X_train, y_train):

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)


    # Logistic Regression
    logistic_model = LogisticRegression(
        max_iter=1000
    )

    logistic_model.fit(
        X_train_scaled,
        y_train
    )


    # KNN
    knn_model = KNeighborsClassifier(
        n_neighbors=5
    )

    knn_model.fit(
        X_train_scaled,
        y_train
    )


    # Decision Tree
    decision_tree_model = DecisionTreeClassifier(
        random_state=42
    )

    decision_tree_model.fit(
        X_train,
        y_train
    )


    models = {
        "Logistic Regression": logistic_model,
        "KNN": knn_model,
        "Decision Tree": decision_tree_model
    }

    return models, scaler


# ============================================================
# PART 6: PREDICT
# ============================================================

def predict(model, X_test, scaler=None, scale=False):

    if scale:
        X_test = scaler.transform(X_test)

    return model.predict(X_test)


# ============================================================
# PART 7: MODEL EVALUATION
# ============================================================

def evaluate_models(
    models,
    X_test,
    y_test,
    scaler
):

    results = []

    print("\n")
    print("=" * 70)
    print("MODEL COMPARISON")
    print("=" * 70)

    for name, model in models.items():

        # Logistic Regression and KNN need scaled data
        if name in ["Logistic Regression", "KNN"]:

            X_test_model = scaler.transform(X_test)

        else:

            X_test_model = X_test


        predictions = model.predict(
            X_test_model
        )


        accuracy = accuracy_score(
            y_test,
            predictions
        )

        precision = precision_score(
            y_test,
            predictions,
            zero_division=0
        )

        recall = recall_score(
            y_test,
            predictions,
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            predictions,
            zero_division=0
        )


        print("\nModel:", name)

        print("Accuracy :", round(accuracy, 4))
        print("Precision:", round(precision, 4))
        print("Recall   :", round(recall, 4))
        print("F1 Score :", round(f1, 4))


        results.append({
            "Model": name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1
        })


        # --------------------------------
        # Confusion Matrix
        # --------------------------------

        cm = confusion_matrix(
            y_test,
            predictions
        )

        display = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=[
                "Not Diabetic",
                "Diabetic"
            ]
        )

        display.plot()

        plt.title(
            "Confusion Matrix - " + name
        )

        filename = (
            "output/confusion_matrix_"
            + name.lower().replace(" ", "_")
            + ".png"
        )

        plt.savefig(filename)

        plt.close()


    results_df = pd.DataFrame(results)

    results_df.to_csv(
        "output/model_comparison.csv",
        index=False
    )


    # --------------------------------
    # Model Comparison Graph
    # --------------------------------

    results_df.set_index("Model")[
        ["Accuracy", "Precision", "Recall", "F1 Score"]
    ].plot(
        kind="bar",
        figsize=(10, 6)
    )

    plt.title("Model Performance Comparison")

    plt.ylabel("Score")

    plt.ylim(0, 1)

    plt.xticks(rotation=0)

    plt.tight_layout()

    plt.savefig(
        "output/model_comparison.png"
    )

    plt.close()


    return results_df


# ============================================================
# PART 8: SAVE MODEL
# ============================================================

def save_model(model, scaler):

    model_data = {
        "model": model,
        "scaler": scaler
    }

    joblib.dump(
        model_data,
        "models/diabetes_model.pkl"
    )

    print(
        "\nBest model saved to:"
    )

    print(
        "models/diabetes_model.pkl"
    )


# ============================================================
# PART 9: USER INPUT PREDICTION
# ============================================================

def user_prediction(model, scaler):

    print("\n")
    print("=" * 60)
    print("DIABETES PREDICTION")
    print("=" * 60)

    print(
        "\nEnter patient details:"
    )

    pregnancies = float(
        input("Pregnancies: ")
    )

    glucose = float(
        input("Glucose: ")
    )

    blood_pressure = float(
        input("BloodPressure: ")
    )

    skin_thickness = float(
        input("SkinThickness: ")
    )

    insulin = float(
        input("Insulin: ")
    )

    bmi = float(
        input("BMI: ")
    )

    diabetes_pedigree = float(
        input(
            "DiabetesPedigreeFunction: "
        )
    )

    age = float(
        input("Age: ")
    )


    input_data = pd.DataFrame(
        [[
            pregnancies,
            glucose,
            blood_pressure,
            skin_thickness,
            insulin,
            bmi,
            diabetes_pedigree,
            age
        ]],
        columns=[
            "Pregnancies",
            "Glucose",
            "BloodPressure",
            "SkinThickness",
            "Insulin",
            "BMI",
            "DiabetesPedigreeFunction",
            "Age"
        ]
    )


    input_scaled = scaler.transform(
        input_data
    )


    prediction = model.predict(
        input_scaled
    )


    print("\nPrediction:")

    if prediction[0] == 1:

        print("Result: Diabetic")

    else:

        print("Result: Not Diabetic")


# ============================================================
# MAIN PROGRAM
# ============================================================

def main():

    print("=" * 70)
    print("ASSIGNMENT 5: DIABETES PREDICTION")
    print("=" * 70)


    # Load
    df = load_data()

    print("\nFirst 5 Rows:")
    print(df.head())


    print("\nDataset Shape:")
    print(df.shape)


    print("\nColumn Names:")
    print(df.columns.tolist())


    print("\nDataset Information:")
    df.info()


    # Clean
    df = clean_data(df)


    # EDA
    create_eda_graphs(df)


    # Split
    X_train, X_test, y_train, y_test = split_data(df)


    # Train
    models, scaler = train_model(
        X_train,
        y_train
    )


    # Evaluate
    results = evaluate_models(
        models,
        X_test,
        y_test,
        scaler
    )


    # Best model based on F1 score
    best_model_name = results.loc[
        results["F1 Score"].idxmax(),
        "Model"
    ]


    best_model = models[
        best_model_name
    ]


    print("\nBest Model:")
    print(best_model_name)


    # Save best model
    save_model(
        best_model,
        scaler
    )


    # User prediction
    user_prediction(
        best_model,
        scaler
    )


    print("\n")
    print("=" * 70)
    print("PROGRAM COMPLETED SUCCESSFULLY")
    print("=" * 70)


# ============================================================
# RUN PROGRAM
# ============================================================

if __name__ == "__main__":
    main()