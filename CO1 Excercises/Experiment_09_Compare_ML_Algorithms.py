from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=5000)
    ),
    "Decision Tree": DecisionTreeClassifier(random_state=42, max_depth=5),
    "K-Nearest Neighbors": make_pipeline(
        StandardScaler(), KNeighborsClassifier(n_neighbors=5)
    )
}

results = []
for name, model in models.items():
    model.fit(X_train, y_train)
    prediction = model.predict(X_test)
    scores = (
        accuracy_score(y_test, prediction),
        precision_score(y_test, prediction),
        recall_score(y_test, prediction),
        f1_score(y_test, prediction)
    )
    results.append((name, *scores))
    print(f"\n{name}")
    print(f"Accuracy : {scores[0]:.4f}")
    print(f"Precision: {scores[1]:.4f}")
    print(f"Recall   : {scores[2]:.4f}")
    print(f"F1-score : {scores[3]:.4f}")

best = max(results, key=lambda row: row[4])  # Highest F1-score
print(f"\nBest model by F1-score: {best[0]}")
print("Choose the model by considering the problem and all evaluation metrics.")
