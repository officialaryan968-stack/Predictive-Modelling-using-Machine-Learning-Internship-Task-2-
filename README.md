# Predictive Modeling Using Machine Learning

## Project Overview
This project fulfills the requirements for building a predictive machine learning model. It utilizes a supervised learning algorithm to predict outcomes based on given data, evaluates the model's accuracy, and generates standard performance visualizations.

## Key Features Implemented
* **Algorithm Selection:** Implements a `RandomForestClassifier` for robust predictive modeling. 
* **Model Training & Testing:** Splits the dataset into training (80%) and testing (20%) sets to ensure objective evaluation.
* **Accuracy Measurement:** Calculates and outputs the overall accuracy score of the predictions.
* **Visualizations:** * Generates a **Confusion Matrix** to visualize true positives, true negatives, false positives, and false negatives.
  * Generates a **ROC Curve** (Receiver Operating Characteristic) with calculated AUC (Area Under the Curve) to evaluate model performance across different classification thresholds.

## Prerequisites
To run this project, you will need Python 3.x and the following libraries installed:
* `pandas`
* `numpy`
* `scikit-learn`
* `matplotlib`
* `seaborn`

You can install these dependencies using pip:
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
