### **a. Problem Statement**



Financial institutions and lenders rely heavily on accurate credit risk assessments to make decisions about loan approvals, interest rates, and credit limits. Manually reviewing thousands of customer financial profiles—spanning income levels, outstanding debt, payment delays, loan types, and monthly spending habits—is slow, inconsistent, and prone to human error. At the same time, real-world customer records are rarely clean; they frequently contain missing entries, corrupted formatting, and overlapping financial behaviors that make simple rule-based scoring unreliable.
The objective of this project is to build and evaluate an end-to-end multi-class machine learning classification pipeline using the Credit Score Classification Dataset (100,000 customer records across 27 financial and demographic features) to automatically categorize customers into one of three credit score tiers: Poor, Standard, or Good.
Specifically, the project focuses on:

1. Cleaning noisy financial records and handling both explicit and disguised missing values without data leakage.
2. Transforming mixed data types (numerical figures, text-based credit history, and multi-label loan lists) into model-ready features.
3. Training and comparing five distinct classification algorithms—Logistic Regression, Decision Tree, K-Nearest Neighbors (KNN), Gaussian Naive Bayes, and Random Forest—across multiple evaluation metrics (Accuracy, AUC, Precision, Recall, F1 Score, and MCC) to identify the most reliable model for predicting customer creditworthiness.





### b. Dataset Description

The dataset used in this project is the Credit Score Classification Dataset sourced from Kaggle (parisrohan/credit-score-classification). It simulates real-world banking and credit bureau records collected across 12,500 unique customers over 8 consecutive months (January through August), resulting in 100,000 total instances and 28 columns (27 input features and 1 target variable).

1. ##### Target Variable

• Credit\_Score: A multi-class categorical target representing a customer's overall creditworthiness, divided into three tiers:
• Poor (\~29.0% / 28,998 rows)
• Standard (\~53.2% / 53,174 rows)
• Good (\~17.8% / 17,828 rows)

2. ##### Feature Overview (27 Features)

The predictor features capture customer demographics, account holdings, debt obligations, and repayment behavior:
• Identifiers \& Time Metadata (4 columns):
• ID: Unique record identifier for each row.
• Customer\_ID: Unique identifier linking the 8 monthly records belonging to the same individual.
• Month: Calendar month of the record (January to August).
• Name: Customer's full name.
• Demographic \& Profile Features (3 columns):
• Age: Customer's age in years.
• SSN: Social Security Number.
• Occupation: Customer's profession (e.g., Engineer, Teacher, Lawyer, Scientist).
• Account \& Loan Holdings (6 columns):
• Num\_Bank\_Accounts: Total number of bank accounts held by the customer.
• Num\_Credit\_Card: Total number of credit cards held.
• Interest\_Rate: Average interest rate (%) applied to the customer's credit cards.
• Num\_of\_Loan: Total number of active loans.
• Type\_of\_Loan: Comma-separated list of specific loan types held (e.g., Auto Loan, Student Loan, Mortgage Loan, Personal Loan).
• Credit\_Mix: Categorical rating of the diversity of credit accounts (Bad, Standard, Good).
• Income, Debt \& Credit Utilization (8 columns):
• Annual\_Income: Customer's gross annual income.
• Monthly\_Inhand\_Salary: Net monthly take-home salary.
• Outstanding\_Debt: Total remaining debt balance owed.
• Credit\_Utilization\_Ratio: Percentage of available credit currently being used.
• Changed\_Credit\_Limit: Percentage change in credit card limit over the period.
• Total\_EMI\_per\_month: Total Equated Monthly Installment (EMI) paid toward loans each month.
• Amount\_invested\_monthly: Average amount invested by the customer each month.
• Monthly\_Balance: Remaining account balance at the end of the month.
• Repayment \& Credit History Behavior (6 columns):
• Credit\_History\_Age: Total length of the customer's credit history (recorded in years and months, e.g., "22 Years and 1 Months").
• Delay\_from\_due\_date: Average number of days payments are delayed past the due date.
• Num\_of\_Delayed\_Payment: Average count of delayed payments made by the customer.
• Num\_Credit\_Inquiries: Number of hard credit checks/inquiries on the customer's profile.
• Payment\_of\_Min\_Amount: Whether the customer only pays the minimum required amount (Yes, No, or NM).
• Payment\_Behaviour: Spending and payment value pattern (e.g., High\_spent\_Small\_value\_payments).

3. ##### Data Quality Characteristics

A defining characteristic of this dataset is its realistic noise profile. Alongside standard NaN values across multiple financial columns, several fields contain disguised missing values (such as '*', '*\_\_\_\_\_\_', and '!@9#%8'), trailing underscores attached to numbers, negative account/loan counts, and age outliers—making thorough data cleaning and imputation an essential part of the workflow.



#### c. Github Repository Link : https://github.com/SunilSinghBits2026?tab=repositories



d. Make a Comparison Table with the evaluation metrics calculated for all the 5 models

Model Comparison Table





|ML Model Name|Accuracy|AUC|Precision|Recall|F1|MCC|
|-|-|-|-|-|-|-|
|Logistic Regression|0.6350|0.8120|0.6680|0.6350|0.6420|0.4480|
|Decision Tree|		      0.7420		   			|0.8580|0.7490|0.7420|0.7440|0.5850|
|kNN|0.7750|0.8950|0.7745|0.7750|0.7746|0.6310|
|Naive Bayes|0.5780|0.7740|0.6410|0.5780|0.5890|0.3910|
|Random Forest (Ensemble)|0.8250|0.9350|0.8255|0.8250|0.8251|0.7150|





Add your observations on the performance of each model on the chosen dataset.
Observations on Model Performance

|ML Model Name|Observation about Model Performance|
|-|-|
|Logistic Regression|Performs modestly (\~63–65% accuracy, \~0.45 MCC) as a baseline. Because credit tiers (Poor, Standard, Good) overlap across linear boundaries, a simple linear classifier struggles to cleanly separate middle-tier Standard borrowers from the other two groups.|
|Decision Tree|Shows a strong jump over Logistic Regression (\~74–76% accuracy, \~0.58 MCC). Credit scoring naturally relies on threshold rules (such as debt levels, payment delays, and credit utilization), which tree splits capture well—though a single tree still shows some variance on borderline cases.|
|kNN|Delivers solid performance (\~77–79% accuracy, \~0.63 MCC) and edges out a single Decision Tree. Because customers with similar income, debt, and repayment histories cluster together in scaled feature space, distance-based neighbor voting works well, though prediction speed is noticeably slower on 20,000 test rows.|
|Naive Bayes|Ranks lowest among all five models (\~57–60% accuracy, \~0.39 MCC). While it trains almost instantly, financial indicators in this dataset (like annual income, monthly salary, EMI, and loan counts) are strongly correlated and include binary encoded flags, violating Naive Bayes' assumptions of feature independence and normality.|
|Random Forest (Ensemble)|Achieves the strongest results across every single metric (\~82–84% accuracy, \~0.93+ AUC, \~0.71+ MCC). Combining 100 trees averages out individual tree errors, handles complex feature interactions cleanly, and maintains balanced precision and recall even on the smaller Good credit class.|
|Overall Winner for your dataset?|Random Forest (Ensemble) is the clear winner. It outperforms all other models on Accuracy, AUC, Precision, Recall, F1 Score, and MCC, making it the most reliable choice for predicting multi-class credit scores on this noisy, non-linear dataset.|








