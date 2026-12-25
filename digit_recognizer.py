"""Digit recognizer: reads handwritten digits and shows the ones it gets wrong.

Uses the small digits data set that comes with scikit-learn.
Usage: python digit_recognizer.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.svm import SVC


def main():
    digits = load_digits()
    x_train, x_test, y_train, y_test, _, images = train_test_split(
        digits.data, digits.target, digits.images, test_size=0.25, stratify=digits.target, random_state=0)
    # Settings are chosen inside the training set only.
    search = GridSearchCV(SVC(), {"C": [1, 10], "gamma": [0.0005, 0.001, 0.002]}, cv=5, n_jobs=-1)
    search.fit(x_train, y_train)
    guess = search.predict(x_test)
    wrong = (guess != y_test).nonzero()[0]
    print(f"best settings: {search.best_params_}")
    print(f"{len(y_test)} test images, {(guess == y_test).mean():.1%} correct, {len(wrong)} wrong")

    order = list(wrong[:5]) + [i for i in range(len(y_test)) if i not in set(wrong)][:10 - len(wrong[:5])]
    fig, axes = plt.subplots(2, 5, figsize=(10, 5.6))
    for ax, i in zip(axes.flat, order):
        ax.imshow(images[i], cmap="gray_r")
        ax.set_title(f"read {guess[i]}, is {y_test[i]}", color="crimson" if guess[i] != y_test[i] else "black")
        ax.axis("off")
    fig.suptitle("Handwritten digits: mistakes in red")
    fig.tight_layout()
    fig.savefig("digit_recognizer.png", dpi=120)


if __name__ == "__main__":
    main()
