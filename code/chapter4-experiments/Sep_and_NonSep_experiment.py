
"""
Author: Sona Parehkar
Date: December 2024
Section:  4.4.1

Purpose: Experiments on Separable and Non-Separable Functions(Sine-Based)

"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score
from tensorflow.keras.callbacks import EarlyStopping
import time

np.random.seed(42)
tf.random.set_seed(42)


d = 100

# Separable function
def separable_function(x):
    return np.sum(np.sin(x * np.pi), axis=1)  

# Non-separable function
def non_separable_function(x):
    return np.sin(np.sum(x, axis=1) * np.pi)  


mse_loss = tf.keras.losses.MeanSquaredError()

# ---------------- Subnetwork Model ------------------ #

def create_sub_network():
    sub_input = keras.Input(shape=(1,))  
    x = keras.layers.Dense(128, activation='relu')(sub_input)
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

#***************************************************************
# ---------------- Fully Connected Model ------------------ #
def create_normal_model():
    model = keras.Sequential([
       keras.Input(shape=(d,)),  
        keras.layers.Dense(128, activation='relu'),
        keras.layers.Dense(128, activation='relu'),
        keras.layers.Dense(128, activation='relu'),
        keras.layers.Dense(1, activation='linear')
    ])
    return model

# ------------------ Generate Data and Training ------------------ #

data = 2. * np.random.random((25000, d)) - 1  
separable_func = separable_function(data)
non_separable_func = non_separable_function(data)


train_size = int(0.8 * data.shape[0])
train_data, test_data = data[:train_size], data[train_size:]
train_sep_func, test_sep_func = separable_func[:train_size], separable_func[train_size:]
train_non_sep_func, test_non_sep_func = non_separable_func[:train_size], non_separable_func[train_size:]

#---------------------------------------------------------#
subnetwork_model_sep = create_subnetwork_model()
subnetwork_model_sep.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001), loss=mse_loss, metrics=['mse'])

#early_stopping = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)

start_time = time.time()
fit_results_sep = subnetwork_model_sep.fit(train_data, train_sep_func, epochs=600, batch_size=64, validation_split=0.2)#, callbacks=[early_stopping])
end_time = time.time()
subnetwork_training_time_sep = end_time - start_time


normal_model_non_sep = create_normal_model()
normal_model_non_sep.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001), loss=mse_loss, metrics=['mse'])

start_time = time.time()
fit_results_non_sep = normal_model_non_sep.fit(train_data, train_non_sep_func, epochs=600, batch_size=64, validation_split=0.2)#, callbacks=[early_stopping])
end_time = time.time()
normal_training_time_non_sep = end_time - start_time

# ------------------ Evaluation ------------------ #
subnetwork_sep_pred = subnetwork_model_sep.predict(test_data)
normal_non_sep_pred = normal_model_non_sep.predict(test_data)

mse_sub_sep = mse_loss(test_sep_func, subnetwork_sep_pred).numpy()
r2_sub_sep = r2_score(test_sep_func, subnetwork_sep_pred)
rmse_sub_sep = np.sqrt(mse_sub_sep)

mse_normal_non_sep = mse_loss(test_non_sep_func, normal_non_sep_pred).numpy()
r2_normal_non_sep = r2_score(test_non_sep_func, normal_non_sep_pred)
rmse_normal_non_sep = np.sqrt(mse_normal_non_sep)

print("Separable Function Results (Sub-Network):")
print(f"  MSE: {mse_sub_sep}")
print(f"  RMSE: {rmse_sub_sep}")
print(f"  R2: {r2_sub_sep}")
print(f"  Training Time: {subnetwork_training_time_sep:.2f} seconds")

print("\nNon-Separable Function Results (Normal Model):")
print(f"  MSE: {mse_normal_non_sep}")
print(f"  RMSE: {rmse_normal_non_sep}")
print(f"  R2: {r2_normal_non_sep}")
print(f"  Training Time: {normal_training_time_non_sep:.2f} seconds")

# ------------------ Plots  ------------------ #
plt.figure(figsize=(12, 6))

plt.subplot(1, 2, 1)
plt.plot(fit_results_sep.history['loss'], label='Training Loss', linestyle='--')
plt.plot(fit_results_sep.history['val_loss'], label='Validation Loss', linestyle='-')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('Sub-Network Model For Separable Function')
plt.legend()


plt.subplot(1, 2, 2)
plt.plot(fit_results_non_sep.history['loss'], label='Training Loss', linestyle='--')
plt.plot(fit_results_non_sep.history['val_loss'], label='Validation Loss', linestyle='-')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('Fully Connected Network For Non-Separable Function')
plt.legend()

plt.tight_layout()
plt.show()

plt.figure(figsize=(12, 6))

plt.subplot(1, 2, 1)
plt.scatter(test_sep_func, subnetwork_sep_pred, alpha=0.6, label='Predicted')
plt.plot([test_sep_func.min(), test_sep_func.max()], [test_sep_func.min(), test_sep_func.max()], 'r--', label='Ideal Fit')
plt.xlabel('True Values')
plt.ylabel('Predicted Values')
plt.title('Separable Function: True vs Predicted')
plt.legend()


plt.subplot(1, 2, 2)
plt.scatter(test_non_sep_func, normal_non_sep_pred, alpha=0.6, label='Predicted')
plt.plot([test_non_sep_func.min(), test_non_sep_func.max()], [test_non_sep_func.min(), test_non_sep_func.max()], 'r--', label='Ideal Fit')
plt.xlabel('True Values')
plt.ylabel('Predicted Values')
plt.title('Non-Separable Function: True vs Predicted')
plt.legend()




idx_sep = np.argsort(test_sep_func)
idx_non_sep = np.argsort(test_non_sep_func)


plt.figure(figsize=(12, 6))


plt.subplot(1, 2, 1)
plt.plot(test_sep_func[idx_sep], label='True Function', color='blue')
plt.plot(subnetwork_sep_pred[idx_sep], label='Predicted Function', color='orange')
plt.xlabel('Sample Index (sorted)')
plt.ylabel('Function Value')
plt.title('Separable Function: True vs Predicted')
plt.legend()


plt.subplot(1, 2, 2)
plt.plot(test_non_sep_func[idx_non_sep], label='True Function', color='blue')
plt.plot(normal_non_sep_pred[idx_non_sep], label='Predicted Function', color='orange')
plt.xlabel('Sample Index (sorted)')
plt.ylabel('Function Value')
plt.title('Non-Separable Function: True vs Predicted')
plt.legend()

plt.tight_layout()
plt.show()

print("\nSub-Network Model Summary (Separable Function):")
subnetwork_model_sep.summary()

print("\nNormal Model Summary (Non-Separable Function):")
normal_model_non_sep.summary()
