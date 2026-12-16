# Traffic Accident Severity Prediction in Recife (2024)

This project was developed as part of a Data Science course and aims to build a complete data science pipeline to predict the severity of traffic accidents in the city of Recife, Brazil, using the **k-Nearest Neighbors (kNN)** algorithm.

## About the Dataset
* **Source:** Recife City Hall Open Data Portal (official 2024 records from CTTU).
* **Initial Volume:** 5,315 observations and 37 features.
* **Target Variable:** `natureza`, indicating the severity of the accident across the following classes:
  * **NO VICTIMS** (Highly predominant class)
  * **WITH VICTIMS**
  * **FATALITY** (Extremely rare class)

---

## Project Deliverables

### Deliverable 1: Exploratory Data Analysis and Diagnosis (EDA)
Focus on understanding the raw data and assessing its initial quality.

* **Data Quality Assessment:** Identification of 12 entirely null columns (such as speed limits), numerical formatting issues (Brazilian decimal comma notation), and data entry errors (future dates).
* **Key Insights:** Identification of extreme class imbalance and strong right-skewness in count-based features (victims, motorcycles). Motorcycle involvement was identified as the feature with the strongest positive correlation with the number of victims.

### Deliverable 2: Data Cleaning, Normalization, and Encoding
Feature preparation and initial validation of the kNN model (k=5).

* **Data Preprocessing:** Removal of irrelevant columns, imputation of missing categorical values with the string `"UNKNOWN"`, and application of IQR-based clipping to count variables.
* **Preserving Data Patterns:** Geographic (latitude/longitude) and temporal features were not subjected to outlier removal to avoid discarding genuine occurrences within the urban area (e.g., accidents during late-night hours or in distant neighborhoods).
* **Results and the Accuracy Illusion:** The model achieved high overall accuracy (~91%), but a moderate Macro F1-Score (~0.49). The analysis revealed that kNN largely overlooks minority classes due to the severe class imbalance. The best-performing combinations included **Quantile Transformer (Normal)** and **Effect Encoding**.

### Deliverable 3: Feature Selection and Dimensionality Reduction

* Application of feature selection techniques to remove noise and assess their direct impact on kNN performance.
* Experiments with dimensionality reduction techniques, including PCA, to address the "curse of dimensionality" caused by high-cardinality features such as neighborhoods.

### Deliverable 4: Data Balancing

* Focus on addressing the extreme class imbalance identified in Deliverable 2.
* Implementation and comparison of oversampling strategies (e.g., SMOTE) and undersampling techniques to improve kNN's ability to identify minority classes, particularly fatal accidents, aiming to increase the Macro F1-Score.

### Final Deliverable: Complete Pipeline and Combination Evaluation

* Integration of all previous stages into a unified pipeline architecture.
* Systematic evaluation of multiple preprocessing combinations through **cross-validation** to ensure the stability and scientific robustness of the kNN results.

---

## Technologies Used

* Python 3
* Pandas & NumPy (Data Manipulation)
* Scikit-Learn (Pipelines, Transformations, and kNN)
* Category Encoders (Effect / Sum Encoding)
* Matplotlib & Seaborn (Data Visualization)
