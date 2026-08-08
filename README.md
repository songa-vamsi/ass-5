# Assignment 5 - Diabetes Prediction

## Problem Statement

Build a Machine Learning application to predict whether a patient
has diabetes.

## Dataset

Pima Indians Diabetes Dataset.

## Objective

Predict whether a patient is:

- Diabetic
- Not Diabetic

## Part 1 - AI, ML and Deep Learning

### Artificial Intelligence

AI is the broader field of creating systems that can perform tasks
that normally require human intelligence.

Example:
Virtual assistants.

### Machine Learning

Machine Learning allows computers to learn patterns from data and
make predictions.

Example:
A diabetes prediction system learns from patient records.

### Deep Learning

Deep Learning uses multi-layer neural networks to learn complex
patterns.

Example:
Medical image analysis.

## Part 2 - Machine Learning Workflow

Data Collection

↓

Data Cleaning

↓

EDA

↓

Feature Engineering

↓

Train-Test Split

↓

Model Training

↓

Prediction

↓

Evaluation

↓

Deployment

## Part 3 - Reusable Functions

The project contains:

- load_data()
- clean_data()
- split_data()
- train_model()
- predict()
- save_model()

## Part 4 - Models

Three Machine Learning models are used:

1. Logistic Regression
2. KNN
3. Decision Tree

## Part 5 - Evaluation

The models are compared using:

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

## Part 6 - Model Saving

Models are saved using joblib.

## Part 7 - User Prediction

The program accepts patient information and predicts:

- Diabetic
- Not Diabetic

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib

## Installation

```bash
py -m pip install -r requirements.txt