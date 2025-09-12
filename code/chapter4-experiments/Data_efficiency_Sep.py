"""
Author: Sona Parehkar
Date: June 2025
Section : 4.5.2 Experiments on Separable Functions / Comparison of Data Efficiency
Purpose:
    Investigate the sample complexity of different neural network models 
    (Subnetwork, Shallow FC, Deep FC) in learning a
    separable function 

"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_squared_error
import time

np.random.seed(42)
tf.random.set_seed(42)


d = 10

def separable_function(x):
    return np.sum(np.sin(x * np.pi), axis=1)

# 3 Networks
def create_sub_network():
    sub_input = keras.Input(shape=(1,))
    x = keras.layers.Dense(64, activation='relu')(sub_input)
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

def create_shallow_model():
    return keras.Sequential([
        keras.Input(shape=(d,)),
        keras.layers.Dense(160, activation='relu'),
        keras.layers.Dense(1, activation='linear')
    ])

def create_deep_model():
    return keras.Sequential([
        keras.Input(shape=(d,)),
        keras.layers.Dense(38, activation='relu'),
        keras.layers.Dense(38, activation='relu'),
        keras.layers.Dense(1, activation='linear')
    ])

# ---------------- Experiment Parameters ---------------- #
target_mse = 0.1
min_samples = 500
max_samples = 4500
step = 500
max_epochs = 500
#---------------------------------------------------------#

model_builders = {
    "Subnetwork": create_subnetwork_model,
    "Shallow FC": create_shallow_model,
    "Deep FC": create_deep_model
}

final_results = {}
mse_histories = {name: [] for name in model_builders}

# ---------------- Training  ---------------- #
def run_experiment(model_fn, name, num_samples):
    X = 2. * np.random.random((num_samples, d)) - 1
    y = separable_function(X)
    
    split = int(0.8 * num_samples)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    
    model = model_fn()
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.01),
                  loss='mse')
    
    early_stop = keras.callbacks.EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True)
    
    history = model.fit(X_train, y_train, epochs=max_epochs, batch_size=32, 
                        validation_split=0.2, verbose=1, callbacks=[early_stop])
    
    y_pred = model.predict(X_test, verbose=0)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    params = model.count_params()
    
    return {
        "MSE": mse,
        "R2": r2,
        "Samples": num_samples,
        "Params": params
    }

# ---------------- Experiment and Plot ---------------- #
for name, builder in model_builders.items():
    print(f"\nstarting experiment for: {name}")
    for n in range(min_samples, max_samples + 1, step):
        result = run_experiment(builder, name, n)
        mse_histories[name].append((n, result["MSE"]))
        print(f"  Samples: {n} -- MSE: {result['MSE']:.5f}, R2: {result['R2']:.4f}")
        
        if result['MSE'] <= target_mse:
            print(f" {name} reached target MSE <= {target_mse} with {n} samples")
            final_results[name] = result
            break
    else:
        print(f" {name} did not reach target MSE <= {target_mse} up to {max_samples} samples.")
        final_results[name] = result


print("\nFinal Results Summary:")
for name, res in final_results.items():
    print(f"{name}: Samples = {res['Samples']}, MSE = {res['MSE']:.5f}, R2 = {res['R2']:.4f}, Params = {res['Params']}")


plt.figure(figsize=(10, 6))
for name, history in mse_histories.items():
    x_vals = [pair[0] for pair in history]
    y_vals = [pair[1] for pair in history]
    plt.plot(x_vals, y_vals, marker='o', label=name)

plt.axhline(y=target_mse, color='gray', linestyle='--', label=f'Target MSE = {target_mse}')
plt.xlabel("Number of Training Samples")
plt.ylabel("Test MSE")
plt.title("Test MSE vs Number of Samples")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("adaptive_mse_vs_samples1.png", dpi=300)
plt.show()
