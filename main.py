from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import numpy as np

from src.predictor import TrajectoryPredictor

app = FastAPI()

# load model 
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

class InputData(BaseModel):
    trajectory: List[List[float]]  # [[x, y, speed], ...]

#To make the code work even when the input length (user input) is shorter than input_len
def adjust_input(traj):
    traj = np.array(traj)
    # Check the format (need to be 2D and have 3 values)
    if traj.ndim != 2 or traj.shape[1] != 3:
        raise HTTPException(status_code=400, detail="Each timestep must contain exactly 3 values: [x, y, speed]")

    # If the input sequence has fewer than input_len timesteps, pad it by repeating the first timestep until it reaches input_len
    if len(traj) < input_len:
        pad = np.repeat(traj[0:1], input_len - len(traj), axis=0)
        traj = np.vstack([pad, traj])

    # If the input sequence is longer than input_len, keep only the last input_len timesteps
    elif len(traj) > input_len:
        traj = traj[-input_len:]

    return traj.reshape(1, input_len, 3)

@app.post("/predict")
def predict(data: InputData):
    X = adjust_input(data.trajectory)
    pred = predictor.predict(X, scaled=False)
    return {
        "prediction": pred.tolist()
    }