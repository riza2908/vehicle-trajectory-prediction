# Vehicle Trajectory Prediction using LSTM

## Overview
This project implements a short-term vehicle trajectory prediction system using Long Short-Term Memory (LSTM) networks trained on traffic simulation data generated from SUMO (Simulation of Urban MObility).

The model predicts future vehicle positions based on historical trajectory sequences consisting of:

- Vehicle position (x, y)
- Vehicle speed (v)

The simulation environment is based on the Nguyen-Dupuis traffic network.

## Features

- SUMO-based traffic simulation
- Vehicle trajectory extraction pipeline
- Sliding window sequence generation
- LSTM trajectory prediction model
- Multiple trajectory evaluation metrics (MAE, ADE, FDE)
- FastAPI inference API
- Docker deployment support

## Project Structure

```text
src/            Source code
data/           Processed data and experiment outputs
model/          Saved trained models
sumo_file/      SUMO network and simulation files
main.py         FastAPI entry point
Dockerfile      Docker deployment
```

## Traffic Network

The traffic simulation is generated using the Nguyen-Dupuis traffic network in SUMO.

### Network Visualization

<p align="center">

<table>
  <tr>
    <td><img src="sumo_file/ND_Network.png" width="350"></td>
    <td><img src="sumo_file/ND_Network_SUMO.png" width="350"></td>
  </tr>
</table>

</p>

### Traffic Demand

| Origin | Destination | Demand (veh/hour) |
|---|---|---|
| 14 | 17 | 400 |
| 14 | 16 | 600 |
| 15 | 17 | 600 |
| 15 | 16 | 200 |

The network contains multiple alternative routes and merging points, making it suitable for trajectory prediction experiments.

---

## Installation

Clone the repository:

```bash
git clone https://github.com/riza2908/vehicle-trajectory-prediction.git
cd vehicle-trajectory-prediction
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Dataset Generation

Vehicle trajectory data is extracted from SUMO simulations using:

```bash
python src/trajectory.py
```

The generated trajectory dataset contains:

| Feature | Description |
|---|---|
| time | Simulation timestep |
| vehicle_id | Vehicle identifier |
| x | Vehicle x-coordinate |
| y | Vehicle y-coordinate |
| speed | Vehicle speed |

The processed trajectory data is stored as CSV files.

---

## Input and Output Definition

The model uses historical trajectory sequences as input and predicts future vehicle positions.

### Input Features

| Feature | Description |
|---|---|
| x | Vehicle x-coordinate |
| y | Vehicle y-coordinate |
| speed | Vehicle speed |

### Input Shape

```python
(input_len, 3)
```

Example:

```python
[
 [x1, y1, v1],
 [x2, y2, v2],
 ...
]
```

### Output Definition

The model predicts future vehicle positions:

```python
(output_len, 2)
```

Example:

```python
[
 [x_future_1, y_future_1],
 [x_future_2, y_future_2],
 [x_future_3, y_future_3]
]
```

---

## Sliding Window Generation

Trajectory sequences are generated using a sliding window approach.

Example:

```text
Input  : t-9 → t
Output : t+1 → t+3
```
Different temporal window sizes are evaluated:

- Input length = 3
- Input length = 5
- Input length = 10

---

## Model Architecture

The trajectory prediction model uses an LSTM-based neural network.

### Architecture

```text
Input Sequence
      ↓
LSTM Layer
      ↓
Dense Layer (ReLU)
      ↓
Output Layer
      ↓
Future Trajectory Prediction
```

### Training Configuration

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Loss Function | Mean Squared Error |
| Batch Size | 64 |
| Epochs | 100 |
| Hidden Size | 64 |

---

## Experimental Results

### Temporal Window Comparison

| Input Length | Features | MAE | ADE | FDE | Direction Error |
|---|---|---|---|---|---|
| 3 | x, y, v | 4.260 | 6.645 | 9.453 | 8.303 |
| 5 | x, y, v | 3.567 | 5.609 | 7.890 | 13.335 |
| 10 | x, y, v | 3.303 | 5.194 | 6.425 | 9.467 |
| 10 | x, y | 3.313 | 5.262 | 7.891 | 6.455 |

This evaluation results can be reproduced by running (need to change number of the input length and features):

```bash
python src/evaluate.py
``` 
---

## Evaluation Metrics

The model performance is evaluated using the following metrics:

- MAE: Mean Absolute Error
- ADE: Average Displacement Error
- FDE: Final Displacement Error
- Direction Error

---

## Trajectory Visualization

Trajectory prediction results using a 10-step input sequence and 3-step prediction horizon, based on (x, y, velocity) features.

<p align="center">
  <img src="data/Prediction_in10_out3_xyv.png" width="700">
</p>

---

## API Deployment

The trained model can be deployed using FastAPI.

Run the API server:

```bash
uvicorn main:app --reload
```

Open Swagger UI:

```text
http://127.0.0.1:8000/docs
```

### Example Input

```json
{
  "trajectory": [
       [2.5099e+03, 4.9952e+03, 0.0000e+00],
       [2.5123e+03, 4.9952e+03, 1.1991e+00],
       [2.5179e+03, 4.9952e+03, 2.8519e+00],
       [2.5270e+03, 4.9952e+03, 4.6714e+00],
       [2.5396e+03, 4.9952e+03, 6.4221e+00],
       [2.5558e+03, 4.9952e+03, 8.2597e+00],
       [2.5735e+03, 4.9952e+03, 9.0617e+00],
       [2.5935e+03, 4.9952e+03, 1.0225e+01],
       [2.6158e+03, 4.9952e+03, 1.1377e+01],
       [2.6401e+03, 4.9952e+03, 1.2369e+01]
  ]
}
```

### Example Output

```json
{
  "prediction": [
    [[2596, 2387], [2387, 2374], [2551, 5882]]
  ]
}
```

---

## Docker Deployment

Build Docker image:

```bash
docker build -t trajectory-prediction .
```

Run container:

```bash
docker run -p 8000:8000 trajectory-prediction
```


