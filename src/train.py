import os
import pickle
import json
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Reshape
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

save_model = "models"
save_data = "data" 
trajectory_data = "data/trajectory.csv"

input_len = 10    # Use the previous 10 time steps of data as input
output_len = 3    # Predict 3 time steps ahead
input_dim = 3     # x, y, speed; If dont want to use speed data, change it into 2
output_dim = 2    # x, y

# Load the trajectory data from the csv file
def load_data(path, speed=True):
    df = pd.read_csv(path)

    print(f"Number of vehicles: {df['vehicle_id'].nunique()}")

    trajectories = []
    trajectory_ids = []

    for vid, group in df.groupby("vehicle_id"):
        group = group.sort_values("time")
        if speed:
            features = group[["x", "y", "speed"]].values
        else:
            features = group[["x", "y"]].values
        trajectories.append(features)
        trajectory_ids.append(vid)

    return trajectories, trajectory_ids

# Create sliding window sequences for trajectory prediction
# For example if input_len = 10 and output_len = 3:
#   Past (t-9 → t) used to predict short-term future positions (t+1 → t+3)

def create_sequences(trajectories, trajectory_ids, input_len, output_len):
    X = []
    y = []
    sample_ids = []

    for vid, traj in zip(trajectory_ids, trajectories):
        if len(traj) >= input_len + output_len:
            for i in range(len(traj) - input_len - output_len):
                X.append(traj[i:i+input_len])
                y.append(traj[i+input_len:i+input_len+output_len, :2])
                sample_ids.append({"vehicle_id": vid, "start_time": i, "t_end_input": i+input_len-1, "t_start_output": i+input_len})

    X = np.array(X)
    y = np.array(y)

    print(f"Data size: X={X.shape}, y={y.shape}")

    return X, y, sample_ids

# MinMax scaling for bounded trajectory features (mapped to [0,1])
def fit_scalers(X_train, y_train):
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()

    scaler_X.fit(X_train.reshape(-1, input_dim))
    scaler_y.fit(y_train.reshape(-1, output_dim))

    return scaler_X, scaler_y

def scale_data(data, scaler, dim):
    shape = data.shape
    data_2d = data.reshape(-1, dim)
    scaled = scaler.transform(data_2d)
    return scaled.reshape(shape)

def save_scalers(scaler_X, scaler_y, input_len, output_len, speed=True):
    os.makedirs(save_model, exist_ok=True)

    tag = "xyv" if speed else "xy"

    scaler_x_name = f"scaler_X_{tag}_in{input_len}_out{output_len}.pkl"
    scaler_y_name = f"scaler_Y_{tag}_in{input_len}_out{output_len}.pkl"

    with open(os.path.join(save_model, scaler_x_name), "wb") as f:
        pickle.dump(scaler_X, f)

    with open(os.path.join(save_model, scaler_y_name), "wb") as f:
        pickle.dump(scaler_y, f)

def save_json(data, input_len, output_len, speed=True):
    os.makedirs(save_data, exist_ok=True)
    tag = "xyv" if speed else "xy"

    ids_name = f"sample_ids_{tag}_in{input_len}_out{output_len}.json"
    with open(os.path.join(save_data, ids_name), "w") as f:
        json.dump(data, f, indent=2)

# Make a LSTM Model
def create_model(hidden_size):
    model = Sequential([
        Input(shape=(input_len, input_dim)),
        LSTM(hidden_size),
        Dense(hidden_size, activation='relu'),
        Dense(output_len * output_dim),
        Reshape((output_len, output_dim))
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='mse',
        metrics=['mae']
    )

    return model

def main():
    speed = True # Change to False if only want to use x and y as an input
    hidden_size = 64
    # Load data
    trajectories, trajectory_ids = load_data(trajectory_data, speed)    # Create dataset
    X, y, sample_ids = create_sequences(trajectories, trajectory_ids, input_len, output_len)

    # Split the data into 70% for training, 15% for validation, and 15% for testing.
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, shuffle=False, random_state=42)

    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, shuffle=False, random_state=42)

    # Scaling
    scaler_X, scaler_y = fit_scalers(X_train, y_train)
    save_scalers(scaler_X, scaler_y, input_len, output_len, speed)
    save_json(sample_ids, input_len, output_len, speed)

    X_train = scale_data(X_train, scaler_X, input_dim)
    X_val   = scale_data(X_val, scaler_X, input_dim)
    X_test  = scale_data(X_test, scaler_X, input_dim)
    #print(f"X_train: {X_train}")

    y_train = scale_data(y_train, scaler_y, output_dim)
    y_val   = scale_data(y_val, scaler_y, output_dim)
    y_test  = scale_data(y_test, scaler_y, output_dim)

    # Save test data

    tag = "xyv" if speed else "xy"

    #os.makedirs(save_data, exist_ok=True)
    X_test_name = f"X_test_{tag}_in{input_len}_out{output_len}.npy"
    y_test_name = f"y_test_{tag}_in{input_len}_out{output_len}.npy"

    np.save(os.path.join(save_data, X_test_name), X_test)
    np.save(os.path.join(save_data, y_test_name), y_test)

    # Build LSTM model
    model = create_model(hidden_size)
    model.summary()

    # Train
    history = model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=100, batch_size=64)

    # Save model
    os.makedirs(save_model, exist_ok=True)
    model_name = f"lstm_model_{tag}_h{hidden_size}_in{input_len}_out{output_len}.h5"
    model.save(os.path.join(save_model, model_name))

    # Evaluate
    loss, mae = model.evaluate(X_test, y_test)
    print(f"Test MAE: {mae:.3f}")

    # Plot
    plt.plot(history.history['loss'], label='train')
    plt.plot(history.history['val_loss'], label='val')
    plt.legend()
    plt.title(f"Training Loss ({tag}_h{hidden_size}_in{input_len}, out{output_len})")
    plt.savefig(f"data/loss_curve_{tag}_h{hidden_size}_in{input_len}, out{output_len}.png")
    plt.show()

if __name__ == "__main__":
    main()