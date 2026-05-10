import numpy as np
import pickle
import tensorflow as tf

class TrajectoryPredictor:
    def __init__(self, model_path, scaler_X_path, scaler_y_path, input_len, input_dim, output_dim):
        self.model = tf.keras.models.load_model(model_path)
        self.input_len = input_len
        self.input_dim = input_dim
        self.output_dim = output_dim

        with open(scaler_X_path, "rb") as f:
            self.scaler_X = pickle.load(f)

        with open(scaler_y_path, "rb") as f:
            self.scaler_y = pickle.load(f)

    def scale_X(self, data):
        shape = data.shape
        data_2d = data.reshape(-1, self.input_dim)
        scaled = self.scaler_X.transform(data_2d)
        return scaled.reshape(shape)

    def inverse_y(self, data):
        shape = data.shape
        data_2d = data.reshape(-1, self.output_dim)
        inv = self.scaler_y.inverse_transform(data_2d)
        return inv.reshape(shape)

    def predict(self, X, scaled=False):
        X = np.asarray(X)
        if not scaled:
            X = self.scale_X(X.reshape(-1, self.input_len, self.input_dim))
        pred = self.model.predict(X, verbose=0)
        pred_inv = self.inverse_y(pred)
        return pred_inv


