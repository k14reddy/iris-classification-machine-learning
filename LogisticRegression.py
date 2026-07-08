import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

iris_df = pd.read_csv("C:/Users/kotla/OneDrive/Desktop/Prime_notes/iris_project/Iris.csv")

X = iris_df.drop(["Id", "Species"], axis=1)

encoder =  LabelEncoder()
y = encoder.fit_transform(iris_df["Species"])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.35, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, random_state=42)
model.fit(X_train, y_train)

y_pred =  model.predict(X_test)

print("Accuracy: ", accuracy_score(y_test, y_pred))
print("Precision: ", precision_score(y_test, y_pred, average="weighted"))
print("Recall: ", recall_score(y_test, y_pred, average="weighted"))
print("f1_score: ", f1_score(y_test, y_pred, average="weighted"))