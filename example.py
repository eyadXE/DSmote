# example.py

import numpy as np
from dsmote import density_aware_smote


def main():
    # ======================================
    # 1. Create an imbalanced dataset
    # ======================================
    np.random.seed(42)

    X_majority = np.random.rand(900, 20)
    y_majority = np.zeros(900)

    X_minority = np.random.rand(100, 20)
    y_minority = np.ones(100)

    X = np.vstack([X_majority, X_minority])
    y = np.concatenate([y_majority, y_minority])

    print("Before DSMOTE:")
    print("Shape:", X.shape)
    print("Class distribution:", dict(zip(*np.unique(y, return_counts=True))))

    # ======================================
    # 2. Apply DSMOTE
    # ======================================
    X_res, y_res, weights = density_aware_smote(X, y)

    # ======================================
    # 3. Results
    # ======================================
    print("\nAfter DSMOTE:")
    print("Shape:", X_res.shape)
    print("Class distribution:", dict(zip(*np.unique(y_res, return_counts=True))))
    print("Class weights:", weights)


if __name__ == "__main__":
    main()