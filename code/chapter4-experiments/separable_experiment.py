"""
Author: Sona Parehkar
Date: December 2024
Section: 4.5.1 

Purpose:
    This code supports Chapter 4 by comparing three neural network architectures 
    (Comparison with Equal Trainable Parameters)
Models evaluated:
    1. Subnetwork model 
    2. Shallow fully connected network 
    3. Deep fully connected network
"""



import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score
import time

np.random.seed(42)
tf.random.set_seed(42)


d = 100


def separable_function(x):
    return np.sum(np.sin(x * np.pi), axis=1)


mse_loss = tf.keras.losses.MeanSquaredError()

# ---------------- Model 1: Subnetwork Model ------------------ #
def create_sub_network():
    sub_input = keras.Input(shape=(1,))
    x = keras.layers.Dense(128, activation='tanh')(sub_input)
    sub_output = keras.layers.Dense(1, activation='linear')(x)
    return keras.Model(inputs=sub_input, outputs=sub_output)

def create_subnetwork_model():
    inputs = keras.Input(shape=(d,))
    sub_outputs = []
    for i in range(d):
        sub_network = create_sub_network()
        sub_outputs.append(sub_network(inputs[:, i:i+1]))
    output = keras.layers.Add()(sub_outputs)
    return keras.Model(inputs=inputs, outputs=output)

# ------------------ Model 2: Shallow Fully Connected ------------------ #
def create_shallow_model():
    model = keras.Sequential([
        keras.Input(shape=(d,)),
        keras.layers.Dense(381, activation='tanh'),
        keras.layers.Dense(1, activation='linear')
    ])
    return model

# ------------------ Model 3: Deep Fully Connected ------------------ #
def create_deep_model():
    model = keras.Sequential([
        keras.Input(shape=(d,)),
        keras.layers.Dense(152, activation='tanh'),
        keras.layers.Dense(152, activation='tanh'),
        #keras.layers.Dense(64, activation='relu'),
        keras.layers.Dense(1, activation='linear')
    ])
    return model

# ------------------ Generate Data ------------------ #
N = 50000
X = 2. * np.random.random((N, d)) - 1
y = separable_function(X)

# Train-test split
split = int(0.8 * N)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# ------------------ Training Setup ------------------ #
def train_and_evaluate(model_fn, name):
    model = model_fn()
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001),
                  loss=mse_loss,
                  metrics=['mse'])
    
    start = time.time()
    history = model.fit(X_train, y_train, epochs=2000, batch_size=64, validation_split=0.2, verbose=0)
    end = time.time()
    
    y_pred = model.predict(X_test)
    mse = mse_loss(y_test, y_pred).numpy()
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    params = model.count_params()
    
    print(f"\n{name} Results:")
    print(f"  MSE: {mse:.4f}")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  R2: {r2:.4f}")
    print(f"  Trainable Parameters: {params}")
    print(f"  Training Time: {end - start:.2f} seconds")

    return model, history, y_pred

# ------------------ Run Experiments ------------------ #
subnet_model, subnet_history, subnet_pred = train_and_evaluate(create_subnetwork_model, "Subnetwork")
shallow_model, shallow_history, shallow_pred = train_and_evaluate(create_shallow_model, "Shallow Fully Connected")
deep_model, deep_history, deep_pred = train_and_evaluate(create_deep_model, "Deep Fully Connected")

# ------------------ Plot Loss ------------------ #
plt.figure(figsize=(15, 4))

for i, (hist, title) in enumerate([
    (subnet_history, "Separable Network"),
    (shallow_history, "Shallow Fully Connected Network"),
    (deep_history, "Deep Fully Connected Network")
]):
    plt.subplot(1, 3, i + 1)
    plt.plot(hist.history['loss'], label='Train Loss')
    plt.plot(hist.history['val_loss'], label='Validation Loss')
    plt.title(f"{title}")
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

plt.tight_layout()
plt.show()

# ------------------ Plot True vs Predicted ----------------- #
plt.figure(figsize=(15, 4))

for i, (y_true, y_pred, title) in enumerate([
    (y_test, subnet_pred, "Separable Network"),
    (y_test, shallow_pred, "Shallow Fully Connected Network"),
    (y_test, deep_pred, "Deep Fully Connected Network")
]):
    plt.subplot(1, 3, i + 1)
    plt.scatter(y_true, y_pred, alpha=0.5, label='Prediction')
    plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', label='Ideal')
    plt.title(f"{title}\nTrue vs Predicted")
    plt.xlabel('True Values')
    plt.ylabel('Predicted Values')
    plt.legend()

plt.tight_layout()
plt.show()
