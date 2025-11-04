

# Titanic Survival Model 🚢💡

## Overview

The **Titanic Survival Model** predicts whether a passenger survived the Titanic disaster based on historical data. 
It uses features like age, gender, fare, and family size to make predictions with a **K-Nearest Neighbors (KNN)** model.

---

## Features

* **Data Preprocessing:** Handle missing values, convert categorical data to numeric, scale features.
* **Feature Engineering:** Added features like `FamilySize` and `IsAlone` to improve performance.
* **Model Training:** Hyperparameter tuning using KNN with GridSearchCV.
* **Evaluation:** Accuracy and confusion matrix with optional heatmap visualization.

---

## How to Run

1. Place `main.py` and your dataset (`Tiatanic-Dataset.csv`) in the same folder.
2. Run the script:

```bash
python main.py
```

3. Output:

* Model Accuracy
* Confusion Matrix
* Confusion matrix heatmap (if plotting is enabled)

---

## Dependencies

You need the following Python packages:

* `pandas`
* `numpy`
* `scikit-learn`
* `matplotlib`
* `seaborn`

You can install them with:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

---

## Results

Accuracy:  80.45%  
confusion matrix
[[95 10]
 [25 49]]



## Future Improvements

* Try more advanced models like Random Forest or XGBoost.
* Handle larger datasets and class imbalances.
* Deploy as a web app for interactive predictions.



## Author

Eleni Abebe
Machine Learning Enthusiast & Data Explorer
