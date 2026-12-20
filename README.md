# Organ Transplant Match Optimization

A machine-learning project that explores donor-recipient compatibility using generated transplant data. It includes a Streamlit dashboard, a model-training workflow, and evaluation visualizations.

## Overview

Organ Transplant Match Optimization is a machine learning project that demonstrates how donor and recipient information can be analyzed to predict potential organ compatibility.

The application uses a synthetic dataset and a Random Forest classification model to predict whether a donor-recipient combination meets the project's predefined matching criteria.

An interactive Streamlit dashboard allows users to explore the dataset, review model performance, analyze matching factors, and generate predictions.

**Important:** This project is an educational prototype. It is not a clinically validated system and must not be used to make real organ allocation or medical decisions.

## Key Features

- **Organ Match Prediction:** Predicts potential matching outcomes using a trained Random Forest classifier.
- **Multiple ML Algorithms:** Compares Logistic Regression, Decision Tree, Random Forest, and Support Vector Machine (SVM).
- **Interactive Dashboard:** Provides an interface built with Streamlit.
- **Donor-Recipient Analysis:** Uses donor, recipient, compatibility, and clinical-style input features.
- **Model Evaluation:** Displays accuracy, precision, recall, F1-score, and ROC-AUC.
- **Data Visualization:** Includes model comparison, confusion matrix, ROC curve, precision-recall curve, and feature importance visualizations.
- **Dataset Exploration:** Allows users to inspect and understand the synthetic dataset.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Web Application | Streamlit |
| Model Persistence | Joblib |
| Development Environment | VS Code, Git, GitHub |

## Machine Learning Workflow

1. Generate and prepare the synthetic dataset.
2. Preprocess numerical and categorical features.
3. Split the dataset into training and testing sets.
4. Train multiple classification algorithms.
5. Compare model performance using evaluation metrics.
6. Select the Random Forest model based on F1-score.
7. Save the trained model and supporting artifacts.
8. Integrate the model into the Streamlit application.

## Dataset and Input Features

The project uses a synthetic dataset containing 6,000 records.

The matching model considers the following features:

| Feature | Description |
|---|---|
| Donor Age | Age of the donor |
| Recipient Age | Age of the recipient |
| Urgency Score | Recipient's predefined urgency score |
| Donor Organ Quality | Organ quality indicator |
| BMI Difference | Difference between donor and recipient BMI |
| Geographical Distance | Distance between donor and recipient |
| Cold Ischemia Time | Time-related organ preservation feature |
| Waitlist Duration | Recipient's waiting period |
| Blood Type Compatibility | Blood group compatibility indicator |
| HLA Match | HLA compatibility indicator |
| Cross Match Result | Cross-match result |
| Organ Type | Type of organ being considered |
| Age Difference | Difference between donor and recipient age |
| Risk Score | Synthetic risk-related feature |

The target variable is `match`, representing the matching outcome generated using predefined rules in the synthetic data-generation process.

## Model Performance

The following results were obtained during model training and evaluation:

| Algorithm | Accuracy | F1-Score |
|---|---:|---:|
| Logistic Regression | 90.17% | 90.15% |
| Decision Tree | 99.58% | 99.58% |
| Random Forest | 99.75% | 99.75% |
| SVM | 93.92% | 93.93% |

### Selected Model: Random Forest

The Random Forest classifier achieved the highest F1-score among the evaluated models.

Reported evaluation metrics:

| Metric | Score |
|---|---:|
| Accuracy | 99.75% |
| Precision | 99.83% |
| Recall | 99.67% |
| F1-Score | 99.75% |
| ROC-AUC | 0.99996 |

**Model evaluation note:** The model was selected using performance on the test split, and the same split was subsequently used for evaluation. Therefore, these results should be treated as preliminary and potentially optimistic rather than as an independent estimate of real-world generalization.

The synthetic target is generated using predefined rules based on the input features. Consequently, high scores primarily demonstrate the model's ability to learn those synthetic patterns. They do not establish clinical accuracy or suitability.

## Project Structure

```text
Organ-Transplant-Match-Optimization/
│
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
│
├── data/
│   └── dataset.csv
│
├── models/
│   ├── best_model.pkl
│   ├── features.pkl
│   ├── metrics.json
│   ├── accuracy_comparison.png
│   ├── confusion_matrix.png
│   ├── feature_importance.png
│   ├── metrics_comparison.png
│   ├── precision_recall_curve.png
│   └── roc_curve.png
│
└── src/
    ├── data_generation.py
    ├── preprocessing.py
    ├── train.py
    ├── evaluate.py
    └── predict.py
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Minchushree/Organ-Transplant-Match-Optimization.git
```

### 2. Navigate to the Project Directory

```bash
cd Organ-Transplant-Match-Optimization
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

## Running the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

The application will open in your browser.

## Training the Model

To generate the synthetic dataset:

```bash
python -m src.data_generation
```

To train and compare the machine learning models:

```bash
python -m src.train
```

To evaluate the selected model:

```bash
python -m src.evaluate
```

Run the training and evaluation commands when you want to regenerate the corresponding model artifacts.

## Application Modules

The Streamlit application includes the following sections:

- **Home:** Project introduction and overview.
- **Prediction:** Enter donor and recipient details to generate a prediction.
- **Dashboard:** View model and project summaries.
- **Analytics:** Explore performance metrics and visualizations.
- **Dataset:** Inspect the synthetic dataset.
- **About:** Understand the project and its purpose.

## Limitations

- The dataset is synthetically generated and does not represent actual patient or donor records.
- Matching outcomes are based on predefined synthetic rules.
- The model has not been validated using real clinical transplant data.
- The reported performance metrics may be optimistic because model selection and evaluation use the same test split.
- Some dashboard visualizations are illustrative and should not be interpreted as independently calculated clinical or experimental findings.
- The application does not incorporate real-world transplant allocation policies or clinical decision-making requirements.

## Future Enhancements

- Evaluate the model using an independent holdout dataset.
- Introduce cross-validation and more rigorous model evaluation.
- Improve explainability using SHAP or other model interpretation techniques.
- Add more robust data validation and error handling.
- Improve dashboard visualizations using actual evaluation outputs.
- Explore deployment and API integration.

## Responsible Use Disclaimer

This project is developed for educational and demonstration purposes only.

It is not intended to replace medical professionals, transplant specialists, clinical compatibility assessments, or official organ allocation systems.

Predictions must not be used to determine real-world transplant eligibility, prioritization, or organ allocation.

## References

- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Pandas Documentation](https://pandas.pydata.org/docs/)
- [NumPy Documentation](https://numpy.org/doc/)
- [Plotly Documentation](https://plotly.com/python/)
  
## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

## Author

**Minchushree D**

GitHub: https://github.com/Minchushree

LinkedIn: https://www.linkedin.com/in/minchushree

---

If you find this project useful, consider giving the repository a ⭐ on GitHub.
