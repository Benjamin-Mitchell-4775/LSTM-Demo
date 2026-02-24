import matplotlib.pyplot as plt
import matplotlib.animation as animation
import random
import numpy as np

fig, ax = plt.subplots()
xs, ys = [], []

actual_outputs = np.load("actual_outputs.npy")
predictions = np.load("predictions.npy")

traj_results = []
actual_traj_results = []

for n in range(0,7113):

    actual_traj_results.append(actual_outputs[n])
    traj_results.append(predictions[n,4])


def animate(i):
    # Add new data and limit to the last 20 points for scrolling
    xs.append(i)
    ys.append(traj_results[i])
    x_data = xs[-7113:]
    y_data = ys[-7113:]
    
    ax.clear()
    ax.plot(x_data, y_data)
    ax.set_title('Real-Time Data')

# Update every 1000ms
ani = animation.FuncAnimation(fig, animate, interval=7113)
plt.show()
