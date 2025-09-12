"""
Author: Sona Parehkar
Date: July 2025
Section : 3.4.1

Purpose :
Supervised Learning of Compositional Functions 
    (Comparison with Equal Neurons)
Models evaluated:
    1. Hirachical  
    2. Shallow fully connected 
    3. Deep fully connected

"""
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import time
import matplotlib.pyplot as plt
from tensorflow.keras.callbacks import EarlyStopping



input_dim =128  
num_samples = 80000  
X = 2. * np.random.random((num_samples, input_dim)) - 1

 
def generate_compositional_function(X):
    d = X.shape[1]  
    pairwise_sin = [np.sin(X[:, i] + X[:, i + 1]) for i in range(0, d, 2)]
    cos_terms = [np.cos(pairwise_sin[i] + pairwise_sin[i + 1]) for i in range(0, len(pairwise_sin), 2)]
    sum_cos = np.sum(cos_terms, axis=0)
    normalized_sum = sum_cos / (d / 4)  
    return np.exp(normalized_sum)

y = generate_compositional_function(X)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)



 # ---------------- Model 1: Hirachical Model ------------------ #
def build_hierarchical_model(input_dim, layer_widths):

    assert input_dim & (input_dim - 1) == 0
    assert len(layer_widths) > 0 
    inputs = tf.keras.Input(shape=(input_dim,))
    
    
    level = [
        tf.keras.layers.Dense(layer_widths[0], activation='relu')(inputs[:, i:i+2])
        for i in range(0, input_dim, 2)
    ]

    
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
    return build_hierarchical_model(input_dim, layer_widths=[4, 4, 8, 16, 16, 8, 8])

model = build_hierarchical_model(
    input_dim=128,
    layer_widths=[4, 4, 8, 16, 16, 8, 8]  
)


# ---------------- Model 2: Shallow FC ------------------ #
def build_shallow_model(input_dim):
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),
        tf.keras.layers.Dense(856, activation='relu'),
        tf.keras.layers.Dense(1)
    ], name="Shallow")


# ---------------- Model 3: Depp FC ------------------ #
def build_deep_model(input_dim):
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),
        tf.keras.layers.Dense(256, activation='relu'),
        tf.keras.layers.Dense(256, activation='relu'),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(16, activation='relu'),
        tf.keras.layers.Dense(8, activation='relu'),
        tf.keras.layers.Dense(1)
    ], name="DeepFC")


histories = {}
preds = {}
results = {}

# ---------------------- Compile and Plots -------------------------# 
def evaluate(model_fn, name):
    model = model_fn(input_dim)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), loss='mse')
    #early_stopping = EarlyStopping(monitor='val_loss', patience=15,restore_best_weights=True)
    start = time.time()
    history = model.fit(X_train, y_train, epochs=1000, batch_size=64, verbose=1, validation_split=0.2)#,callbacks=[early_stopping])
    duration = time.time() - start
    y_pred = model.predict(X_test, verbose=0).flatten()
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    
    histories[name] = history
    preds[name] = y_pred
    results[name] = {"MSE": mse, "R2": r2, "Params": model.count_params()}

    print(f"{name} Model (Dim {input_dim})")
    print(f"  Params: {model.count_params()}")
    print(f"  MSE: {mse:.4f}")
    print(f"  R2: {r2:.4f}")
    print(f"  Time: {round(duration, 2)} sec\n")


evaluate(build_hierarchical_model_fixed, "Hierarchical")
evaluate(build_shallow_model, "Shallow")
evaluate(build_deep_model, "Deep FC")


print("\nModel Performance Summary:")
for name, res in results.items():
    params = res['Params']
    mse = res['MSE']
    r2 = res['R2']
    print(f"{name}: Params = {params}, MSE = {mse:.4f}, R2 = {r2:.4f}")



plt.figure(figsize=(18, 5))
for i, name in enumerate(results):
    plt.subplot(1, 3, i+1)
    plt.scatter(y_test, preds[name], alpha=0.5)
    plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], 'r--')
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.title(f"{name} Model")
plt.suptitle(f"Actual vs Predicted (Input Dim = {input_dim})", fontsize=16)
plt.tight_layout()
plt.savefig("actual_vs_predicted.png", dpi=300, bbox_inches='tight')
plt.close()

plt.figure(figsize=(14, 6))
for name, history in histories.items():
    plt.plot(history.history['loss'], '--', label=f'{name} Train')
    plt.plot(history.history['val_loss'], label=f'{name} Val')
plt.xlabel('Epoch')
plt.ylabel('MSE Loss')
plt.title(f'Training and Validation Loss (Input Dim = {input_dim})')
plt.legend()
plt.grid(True)
plt.savefig("full_loss_curve.png", dpi=300, bbox_inches='tight')
plt.close()

start_epoch = 30 
plt.figure(figsize=(14, 6))
for name, history in histories.items():
    plt.plot(
        range(start_epoch, len(history.history['loss'])),
        history.history['loss'][start_epoch:], '--', label=f'{name} Train'
    )
    plt.plot(
        range(start_epoch, len(history.history['val_loss'])),
        history.history['val_loss'][start_epoch:], label=f'{name} Val'
    )
plt.xlabel('Epoch')
plt.ylabel('MSE Loss')
plt.title(f'Loss Curve from Epoch {start_epoch} (Input Dim = {input_dim})')
plt.legend()
plt.grid(True)
plt.savefig("loss_curve_from_epoch_30.png", dpi=300, bbox_inches='tight')
plt.close()