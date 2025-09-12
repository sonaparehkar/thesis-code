"""

Author: Sona Parehkar
Date: July 2025
Section : 3.4.2

Purpose: Supervised Learning of Compositional Functions
This script evaluates three neural network architectures:
1. Hierarchical model
2. Shallow FC
3. Deep FC
In terms of size of dataset and accuracy.
"""

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import time
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

input_dim = 32
data_sizes = [1000, 2500, 5000, 10000, 20000, 30000]
results_all = {size: {} for size in data_sizes}

def generate_compositional_function(X):
    d = X.shape[1]
    pairwise_sin = [np.sin(X[:, i] + X[:, i + 1]) for i in range(0, d, 2)]
    cos_terms = [np.cos(pairwise_sin[i] + pairwise_sin[i + 1]) for i in range(0, len(pairwise_sin), 2)]
    sum_cos = np.sum(cos_terms, axis=0)
    normalized_sum = sum_cos / (d / 4)
    return np.exp(normalized_sum)


def build_hierarchical_model(input_dim, layer_widths):
    assert input_dim & (input_dim - 1) == 0
    assert len(layer_widths) > 0
    inputs = tf.keras.Input(shape=(input_dim,))
    level = [tf.keras.layers.Dense(layer_widths[0], activation='relu')(inputs[:, i:i+2])
             for i in range(0, input_dim, 2)]
    for width in layer_widths[1:]:
        next_level = []
        for i in range(0, len(level), 2):
            merged = tf.keras.layers.Concatenate()([level[i], level[i+1]])
            h = tf.keras.layers.Dense(width, activation='relu')(merged)
            next_level.append(h)
        level = next_level
    output = tf.keras.layers.Dense(1)(level[0])
    return tf.keras.Model(inputs=inputs, outputs=output, name="Hierarchical")

def build_hierarchical_model_fixed(input_dim):
    return build_hierarchical_model(input_dim, layer_widths=[4, 8, 4, 2, 1])

def build_shallow_model(input_dim):
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),
        tf.keras.layers.Dense(156, activation='relu'),
        tf.keras.layers.Dense(1)
    ], name="Shallow")

def build_deep_model(input_dim):
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(16, activation='relu'),
        tf.keras.layers.Dense(8, activation='relu'),
        tf.keras.layers.Dense(4, activation='relu'),
        tf.keras.layers.Dense(1)
    ], name="DeepFC")


for size in data_sizes:
    print(f"\n Training with {size} samples")
    np.random.seed(42)
    X = 2. * np.random.random((size, input_dim)) - 1
    y = generate_compositional_function(X)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    for name, model_fn in [("Hierarchical", build_hierarchical_model_fixed),
                           ("Shallow", build_shallow_model),
                           ("DeepFC", build_deep_model)]:
        model = model_fn(input_dim)
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), loss='mse')
        start = time.time()
        model.fit(X_train, y_train, epochs=400, batch_size=32, verbose=0, validation_split=0.2)
        duration = time.time() - start
        y_pred = model.predict(X_test, verbose=0).flatten()
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        results_all[size][name] = {"MSE": mse, "R2": r2, "Params": model.count_params(), "Time": duration}
        print(f"{name}: MSE = {mse:.4f}, R2 = {r2:.4f}, Params = {model.count_params()}")


print("\nFinal Summary (Test MSE):")
for size in data_sizes:
    print(f"\nData size: {size}")
    for name in ["Hierarchical", "Shallow", "DeepFC"]:
        res = results_all[size].get(name, {})
        print(f"{name:12s} : MSE: {res['MSE']:.4f}, R2: {res['R2']:.4f}, Params: {res['Params']}, Time: {res['Time']:.1f}s")
