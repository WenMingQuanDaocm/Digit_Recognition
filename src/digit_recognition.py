from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier


RANDOM_STATE = 42
DATA_HOME = "data"
RESULTS_DIR = Path("results")


def load_mnist_subset():
    X, y = fetch_openml(
        "mnist_784",
        version=1,
        return_X_y=True,
        parser="auto",
        data_home=DATA_HOME,
    )

    X = X / 255.0
    y = y.astype(int)

    indices = np.random.RandomState(RANDOM_STATE).permutation(len(X))[:10000]

    if hasattr(X, "iloc"):
        X = X.iloc[indices].to_numpy(dtype=np.float32)
    else:
        X = np.asarray(X, dtype=np.float32)[indices]

    if hasattr(y, "iloc"):
        y = y.iloc[indices].to_numpy(dtype=int)
    else:
        y = np.asarray(y, dtype=int)[indices]

    return train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=RANDOM_STATE,
    )


def evaluate_knn(X_train, X_test, y_train, y_test):
    results = []
    best_model = None
    best_result = None

    for n_neighbors in [1, 3, 5, 7, 9]:
        model = KNeighborsClassifier(n_neighbors=n_neighbors)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        result = {
            "n_neighbors": n_neighbors,
            "accuracy": accuracy_score(y_test, y_pred),
            "macro_f1": f1_score(y_test, y_pred, average="macro"),
        }
        results.append(result)

        if best_result is None or result["accuracy"] > best_result["accuracy"]:
            best_model = model
            best_result = result

    pd.DataFrame(results).to_csv(RESULTS_DIR / "knn_results.csv", index=False)
    return best_model, best_result


def evaluate_mlp(X_train, X_test, y_train, y_test):
    results = []
    best_model = None
    best_result = None
    best_pred = None

    for hidden_layer_sizes in [(50,), (100,), (100, 50), (200, 100)]:
        model = MLPClassifier(
            hidden_layer_sizes=hidden_layer_sizes,
            activation="relu",
            max_iter=50,
            batch_size=128,
            early_stopping=True,
            random_state=RANDOM_STATE,
        )
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        result = {
            "hidden_layer_sizes": str(hidden_layer_sizes),
            "accuracy": accuracy_score(y_test, y_pred),
            "macro_f1": f1_score(y_test, y_pred, average="macro"),
        }
        results.append(result)

        if best_result is None or result["accuracy"] > best_result["accuracy"]:
            best_model = model
            best_result = result
            best_pred = y_pred

    pd.DataFrame(results).to_csv(RESULTS_DIR / "mlp_results.csv", index=False)
    return best_model, best_result, best_pred


def save_final_result(knn_result, mlp_result):
    with open(RESULTS_DIR / "final_result.txt", "w", encoding="utf-8") as f:
        f.write("Best KNN Model\n")
        f.write(f"n_neighbors: {knn_result['n_neighbors']}\n")
        f.write(f"Accuracy: {knn_result['accuracy']:.6f}\n")
        f.write(f"Macro-F1: {knn_result['macro_f1']:.6f}\n\n")

        f.write("Best MLP Model\n")
        f.write(f"hidden_layer_sizes: {mlp_result['hidden_layer_sizes']}\n")
        f.write(f"Accuracy: {mlp_result['accuracy']:.6f}\n")
        f.write(f"Macro-F1: {mlp_result['macro_f1']:.6f}\n")


def save_mlp_class_f1(y_test, y_pred):
    class_f1 = f1_score(
        y_test,
        y_pred,
        labels=np.arange(10),
        average=None,
    )
    pd.DataFrame(
        {
            "digit": np.arange(10),
            "f1": class_f1,
        }
    ).to_csv(RESULTS_DIR / "mlp_class_f1.csv", index=False)


def main():
    RESULTS_DIR.mkdir(exist_ok=True)

    X_train, X_test, y_train, y_test = load_mnist_subset()

    _, best_knn_result = evaluate_knn(X_train, X_test, y_train, y_test)
    _, best_mlp_result, best_mlp_pred = evaluate_mlp(
        X_train,
        X_test,
        y_train,
        y_test,
    )

    save_final_result(best_knn_result, best_mlp_result)
    save_mlp_class_f1(y_test, best_mlp_pred)

    print("Results saved to results/")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    main()
