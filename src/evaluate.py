import numpy as np
import json
from predictor import TrajectoryPredictor
from evaluator import Evaluator

input_len = 10
output_len = 3
input_dim = 3
output_dim = 2

hidden_size = 64

speed = True #If the input data is x, y and speed (v)
tag = "xyv" if speed else "xy"

predictor = TrajectoryPredictor(
    f"models/lstm_model_{tag}_h{hidden_size}_in{input_len}_out{output_len}.h5",
    f"models/scaler_X_{tag}_in{input_len}_out{output_len}.pkl",
    f"models/scaler_Y_{tag}_in{input_len}_out{output_len}.pkl",
    input_len,
    input_dim,
    output_dim
)

evaluator = Evaluator()

# Load veh_ids
with open(f"data/sample_ids_{tag}_in{input_len}_out{output_len}.json", "r") as f:
    sample_ids = json.load(f)

X_test = np.load(f"data/X_test_{tag}_in{input_len}_out{output_len}.npy")
y_test = np.load(f"data/y_test_{tag}_in{input_len}_out{output_len}.npy")

print(f"Loaded test data: {X_test.shape}")

# predict the y
y_pred_inv = predictor.predict(X_test, scaled=True)

y_test_inv = predictor.inverse_y(y_test)

#print(y_pred_inv)

mae, ade, fde = evaluator.compute_metrics(y_pred_inv, y_test_inv)

print(f"MAE:, {mae:.3f}")
print(f"ADE:, {ade:.3f}")
print(f"FDE:, {fde:.3f}")

direction_errors = []

for i in range(len(y_pred_inv)):
    err = evaluator.compute_direction_error(y_pred_inv[i], y_test_inv[i])
    direction_errors.append(err)

mean_dir_error = np.mean(direction_errors)

print(f"Average of Direction Error (deg): {mean_dir_error:.3f}")

#Visualization
evaluator.plot_samples(y_pred_inv, y_test_inv, sample_ids, input_len, output_len, num_samples=9)