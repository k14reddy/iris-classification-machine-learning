import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

iris_df = pd.read_csv("C:/Users/kotla/OneDrive/Desktop/Prime_notes/iris_project/Iris.csv")

X = iris_df.drop(["Id", "Species"], axis=1)

encoder =  LabelEncoder()
y = encoder.fit_transform(iris_df["Species"])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.35, random_state=42)

pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('knn', KNeighborsClassifier())
])

param_grid = {"knn__n_neighbors" : range(1, 21)}

classifierCV = GridSearchCV(
    pipeline,
    param_grid,
    cv=5,
    scoring="accuracy"
)

classifierCV.fit(X_train, y_train)
y_pred = classifierCV.predict(X_test)

print("Accuracy: ", accuracy_score(y_test, y_pred))
print("Precision: ", precision_score(y_test, y_pred, average="weighted"))
print("Recall: ", recall_score(y_test, y_pred, average="weighted"))
print("f1_score: ", f1_score(y_test, y_pred, average="weighted"))