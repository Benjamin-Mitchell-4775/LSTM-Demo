import numpy as np
# import tensorflow as tf
# from sklearn.model_selection import train_test_split
# from tensorflow.keras.models import Sequential
# from tensorflow.keras.layers import LSTM, Dense, Dropout
# from tensorflow.keras.optimizers import Adam
# from tensorflow.keras.models import load_model
# from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
from scipy.interpolate import splrep, BSpline
import joblib 
import time 
import pandas as pd
from datetime import datetime
import os


actual_outputs = np.load("actual_outputs.npy")
predictions = np.load("predictions.npy")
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