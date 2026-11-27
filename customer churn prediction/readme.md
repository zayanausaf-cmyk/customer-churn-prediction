# customer churn prediction

a beginner machine learning project exploring customer churn using python and logistic regression.

## about the project

for this project, i wanted to move beyond basic data analysis and try building an actual machine learning model.

i used a telecommunications customer dataset to explore why customers might leave a service and whether their behaviour and account information could help predict churn.

the goal was to build a classification model that could distinguish between customers who are likely to leave and those who are likely to stay.

## what i explored

- does the type of contract have a relationship with customer churn?
- are customers with shorter tenures more likely to leave?
- can customer information be used to predict churn?
- how accurately can a logistic regression model classify customers?

## tools and libraries

- python
- pandas – data cleaning and manipulation
- numpy – numerical operations
- matplotlib – visualisation
- seaborn – statistical charts
- scikit-learn – preprocessing, model training and evaluation

## what i did

1. loaded and inspected the telecommunications dataset.
2. removed the customer ID column.
3. converted total charges into a numerical format.
4. handled missing values.
5. explored relationships between contract types, tenure and churn.
6. separated the features from the target variable.
7. encoded categorical variables and scaled numerical features.
8. trained a logistic regression classifier.
9. evaluated the model using accuracy, precision, recall, F1-score and ROC-AUC.
10. visualised the results using a confusion matrix.

## model

i used logistic regression as the classification algorithm.

i chose it because it is relatively straightforward to understand and provides a good starting point for learning supervised machine learning.

the preprocessing and model training are combined into a scikit-learn pipeline to keep the workflow organised.

## results

the model's performance is evaluated using a separate test dataset.

the main evaluation metrics include:

- accuracy
- precision
- recall
- F1-score
- ROC-AUC

actual results will depend on the data cleaning and model configuration used.

## project structure

```text
customer-churn-prediction/
│
├── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── churn_prediction.py
├── README.md
└── requirements.txt
```

## running the project

clone the repository:

```bash
git clone YOUR_REPOSITORY_LINK
```

install dependencies:

```bash
pip install -r requirements.txt
```

run the script:

```bash
python churn_prediction.py
```

## what i learned

this project gave me my first practical experience with supervised machine learning.

i learned how to prepare data for a classification model, work with categorical variables, split datasets into training and testing sets and evaluate model performance.

i also got a better understanding of why accuracy alone isn't always enough when evaluating a machine learning model.

## a note on development

this is one of my first attempts at building a machine learning project. i used AI tools occasionally to help understand concepts, troubleshoot errors and improve the implementation.

i worked through the code and used the project as an opportunity to learn how the different stages of a machine learning workflow fit together.

more projects to come.