# E-Commerce Fraud Detection Pipeline (Project 2)

## 📌 Overview
This repository contains an end-to-end Supervised Learning pipeline for detecting fraudulent e-commerce transactions. Built as part of the DecodeLabs Data Science Training, this project addresses real-world class imbalance using Synthetic Minority Over-sampling Technique (SMOTE) and compares Logistic Regression and Random Forest models using strict evaluation metrics.

---

## ⚙️ Key Workflow & Methodology

* **Target Variable Setup:** Engineered a binary `IsFraud` target column identifying high-value (> 2,000) cancelled or returned transactions.
* **Class Imbalance Handling:** Applied **SMOTE** exclusively on the training set to rebalance the minority fraud class without causing data leakage.
* **Feature Scaling & Training:** Standardized feature distributions using `StandardScaler` and trained two distinct algorithms:
  * **Logistic Regression** (Linear baseline)
  * **Random Forest** (Ensemble tree classifier)
* **Strict Metric Evaluation:** Evaluated performance using Precision, Recall, $F_1$-Score, and **ROC-AUC (0.95)** rather than simple accuracy.
* **Visual Diagnostics:** Built side-by-side ROC curve comparison plots and confusion matrix heatmaps to inspect true vs. false positives.

---

## 📂 Repository Structure

```text
.
├── cleaned_ecommerce_dataset.csv     # Processed dataset from Project 1
├── task_02_Saad_Khan_DS_Lab.ipynb    # Project 2 Jupyter Notebook
└── README.md                         # Project documentation
```

---

## 🚀 Getting Started

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/Saadkhan-777/Task_02_Saad_Khan_DS_Lab.git](https://github.com/Saadkhan-777/Task_02_Saad_Khan_DS_Lab.git)
   cd Task_02_Saad_Khan_DS_Lab
   ```

2. **Install dependencies:**
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn
   ```

3. **Execute notebook:**
   Open `task_02_Saad_Khan_DS_Lab.ipynb` sequentially in Jupyter Notebook or VS Code.
