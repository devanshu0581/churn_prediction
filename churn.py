import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

import matplotlib.pyplot as plt
import seaborn as sns


df = pd.read_csv("customer_churn.csv")

print(df.head())
print(df.info())



if "customerID" in df.columns:
    df.drop("customerID", axis=1, inplace=True)


if "TotalCharges" in df.columns:
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce"
    )

df.dropna(inplace=True)



encoder = LabelEncoder()

for col in df.select_dtypes(include="object").columns:
    df[col] = encoder.fit_transform(df[col])



X = df.drop("Churn", axis=1)
y = df["Churn"]


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)



models = {

    "Logistic Regression":
    LogisticRegression(),

    "Random Forest":
    RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),

    "SVM":
    SVC()
}


results = {}


for name, model in models.items():

    model.fit(
        X_train,
        y_train
    )

    prediction = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        prediction
    )

    results[name] = accuracy


    print("\nModel:", name)

    print(
        "Accuracy:",
        accuracy
    )

    print(
        classification_report(
            y_test,
            prediction
        )
    )


print("\nModel Comparison")

for model, score in results.items():
    print(
        model,
        ":",
        round(score*100,2),
        "%"
    )


best_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

best_model.fit(
    X_train,
    y_train
)

y_pred = best_model.predict(X_test)


cm = confusion_matrix(
    y_test,
    y_pred
)


sns.heatmap(
    cm,
    annot=True,
    fmt="d"
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Churn Confusion Matrix")

plt.show()


sample = X_test[0].reshape(1,-1)

prediction = best_model.predict(sample)

if prediction[0] == 1:
    print("Customer will Churn")

else:
    print("Customer will Stay")