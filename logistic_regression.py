#!/usr/bin/env python3
"""
Regresión logística con regularización L2 usando SGDClassifier de sklearn.
Requiere: numpy, scikit-learn
"""

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import SGDClassifier

def main():
    # Cargar datos
    X_train = np.genfromtxt('X_train.csv', delimiter=',', skip_header=1)
    X_test  = np.genfromtxt('X_test.csv', delimiter=',', skip_header=1)
    y_train = np.genfromtxt('y_train.csv', delimiter=',', skip_header=1)
    y_test  = np.genfromtxt('y_test.csv', delimiter=',', skip_header=1)

    # Estandarizar
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    # Modelo: SGD con pérdida logística (equivalente a regresión logística)
    # y regularización L2 (alpha = 0.0001)
    model = SGDClassifier(loss='log_loss', penalty='l2', alpha=0.0001,
                          random_state=42, max_iter=1000, tol=1e-3)

    model.fit(X_train_scaled, y_train)

    train_acc = model.score(X_train_scaled, y_train)
    test_acc  = model.score(X_test_scaled, y_test)

    print(f'Train score: {train_acc:.4f}')
    print(f'Test score:  {test_acc:.4f}')

if __name__ == '__main__':
    main()