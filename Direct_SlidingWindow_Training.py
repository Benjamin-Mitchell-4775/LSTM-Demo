import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
from scipy.interpolate import splrep, BSpline
import joblib 
import time 
import pandas as pd
from datetime import datetime
import os


def build_windows_from_struct(inp, out, window_size):
    """
    data: array (n_traj, n_time, n_feat)
    window_size: length of history to use

    returns:
        X -> (n_samples, window_size, n_feat)
        y -> (n_samples,) or (n_samples, k)
    """
    X, y = [], []

    n_traj, n_time, n_feat = inp.shape

    X_padded = np.zeros((n_traj * n_time, window_size, n_feat))
    y        = []

    sample_i = 0
    for traj in range(n_traj):
        for t in range(1, n_time):
            history = inp[traj, max(0, t - window_size):t, :]
            hist_len = history.shape[0]
            # Right-align the available history in the padded window
            X_padded[sample_i, -hist_len:, :] = history
            y.append(out[traj, t])
            sample_i += 1

    X_padded = X_padded[:sample_i]
    y = np.array(y)
    y = y[:, np.newaxis]


    return X_padded, y




input_filenames = 'inputVals_LSTM.npy'
output_filename = 'outputVals_LSTM.npy'

inputs = np.load(input_filenames)
outputs = np.load(output_filename)

# Example usage
window_size = 15

X, y = build_windows_from_struct(inputs, outputs, window_size)

# # Choose how many windows to export
# N = 8000   # for example, export only the first 100 windows

# n_samples, window_size, n_features = X.shape
# N = min(N, n_samples)       # in case N > total samples

# flat_X = X[:N].reshape(N, window_size * n_features)

# cols = [f"f{f}_t{t}" for t in range(window_size) for f in range(n_features)]

# df = pd.DataFrame(flat_X, columns=cols)
# df['target_y'] = y[:N]

# df.to_excel("windows_sampled.xlsx", index=False)
# print(f"Saved the first {N} windows to windows_sampled.xlsx")


# Split the data into training, validation, and testing sets
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)
print(f"Training input shape: {X_train.shape}, Training output shape: {y_train.shape}")
print(f"Validation input shape: {X_val.shape}, Validation output shape: {y_val.shape}")
print(f"Testing input shape: {X_test.shape}, Testing output shape: {y_test.shape}")
np.save('Y_Test.npy', y_test, allow_pickle=True)

  
# Normalize the input data
input_scaler = MinMaxScaler()
input_scaler.fit(X_train.reshape(-1, X_train.shape[2]))  # Fit scaler on training data
X_train_normalized = input_scaler.transform(X_train.reshape(-1, X_train.shape[2])).reshape(X_train.shape)
X_val_normalized = input_scaler.transform(X_val.reshape(-1, X_val.shape[2])).reshape(X_val.shape)
X_test_normalized = input_scaler.transform(X_test.reshape(-1, X_test.shape[2])).reshape(X_test.shape)
np.save('X_Test_Normalized_smoothed.npy', X_test_normalized, allow_pickle=True)

# Normalize the output data
output_scaler = MinMaxScaler()
output_scaler.fit(y_train.reshape(-1, 1))  # Fit scaler on training data
y_train_normalized = output_scaler.transform(y_train.reshape(-1, 1)).reshape(y_train.shape)
y_val_normalized = output_scaler.transform(y_val.reshape(-1, 1)).reshape(y_val.shape)
y_test_normalized = output_scaler.transform(y_test.reshape(-1, 1)).reshape(y_test.shape)
np.save('y_test_normalized_smoothed.npy', y_test_normalized, allow_pickle=True)


# Save Input and Output Scalers
joblib.dump(input_scaler, 'InputScaler_smoothed.gz')
joblib.dump(output_scaler, 'OutputScaler_smoothed.gz')



# Model parameters
num_features = X_train_normalized.shape[2]
num_hidden = 100
batch_size = 4
epochs = 1

# Build the model
model = Sequential([
    tf.keras.layers.InputLayer(input_shape=(None, num_features)),
    LSTM(num_hidden, return_sequences=True),
    LSTM(num_hidden, return_sequences=True),
    Dense(50, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='linear')
])
# Compile the model
model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
# Summarize the model
model.summary()
# Fit the model
history = model.fit(X_train_normalized, y_train_normalized,
                    batch_size=batch_size,
                    epochs=epochs,
                    validation_data=(X_val_normalized, y_val_normalized),
                    shuffle=False)
# Save the model
model.save('lstm_seq2seq_model_smoothed.h5')
model.save('lstm_seq2seq_model_smoothed.keras') 
# Evaluate the model on the test set
test_loss = model.evaluate(X_test_normalized, y_test_normalized)
print(f"Test loss: {test_loss}")
# Predict the outputs
predictions = model.predict(X_test_normalized)
# Inverse transform the predictions to original scale
predictions = output_scaler.inverse_transform(predictions.reshape(-1, 1)).reshape(predictions.shape)
actual_outputs = output_scaler.inverse_transform(y_test_normalized.reshape(-1, 1)).reshape(y_test.shape)


traj_results = []
actual_traj_results = []


for n in range(0,7113):

    actual_traj_results.append(actual_outputs[n])
    traj_results.append(predictions[n,4])

plt.figure(figsize=(10, 6))
plt.plot(actual_traj_results, label='Actual')
plt.plot(traj_results, label='Predicted')
plt.title('Actual vs Predicted on Test Sequence')
plt.xlabel('Time Step')
plt.ylabel('Control Trajectory')
plt.legend()
#plt.show()
figname = 'testLSTM'+str(00)+'.png'
plt.savefig(figname)

# Plot the results for a specific test sequence
def plot_test_sequence(test_index):
    plt.figure(figsize=(10, 6))
    plt.plot(actual_outputs[test_index].flatten(), label='Actual')
    plt.plot(predictions[test_index].flatten(), label='Predicted')
    plt.title('Actual vs Predicted on Test Sequence')
    plt.xlabel('Time Step')
    plt.ylabel('Control Trajectory')
    plt.legend()
    #plt.show()
    figname = 'testLSTM'+str(test_index)+'.png'
    plt.savefig(figname)
# Example usage: plot the performance for the first test sequence

test_index = 0
for test_index in range(0,10):

    plot_test_sequence(test_index)
