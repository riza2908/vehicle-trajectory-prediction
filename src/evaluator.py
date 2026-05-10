import numpy as np
import matplotlib.pyplot as plt

class Evaluator:
    def compute_metrics(self, y_pred_inv, y_test_inv):
        mae = np.mean(np.abs(y_pred_inv - y_test_inv))

        ade = np.mean(np.linalg.norm(y_pred_inv - y_test_inv, axis=2))

        fde = np.mean(np.linalg.norm(y_pred_inv[:, -1, :] - y_test_inv[:, -1, :],axis=1))

        return mae, ade, fde

    def compute_direction_error(self, y_pred, y_true):
        
        angles = []

        for t in range(len(y_true) - 1):
            # displacement vector
            vec_gt = y_true[t+1] - y_true[t]
            vec_pred = y_pred[t+1] - y_pred[t]

            # norm
            norm_gt = np.linalg.norm(vec_gt)
            norm_pred = np.linalg.norm(vec_pred)

            # skip if the movement is too small
            if norm_gt < 1e-4 or norm_pred < 1e-4:
                continue

            # cosine similarity
            cos_theta = np.dot(vec_gt, vec_pred) / (norm_gt * norm_pred)

            # numerical stability (floating point can make an error when using np.arccos)
            cos_theta = np.clip(cos_theta, -1.0, 1.0)

            angle = np.arccos(cos_theta)  # radians
            angles.append(angle)

        if len(angles) == 0:
            return 0.0

        angles_deg = np.degrees(np.mean(angles))

        return angles_deg 

    def plot_samples(self, y_pred_inv, y_test_inv, sample_ids, input_len, output_len, num_samples):

        rows, cols = 3, 3
        fig, axes = plt.subplots(rows, cols, figsize=(12, 8))
        axes = axes.flatten()
        for i in range(num_samples):
            ax = axes[i]

            gt = y_test_inv[i]
            pred = y_pred_inv[i]

            dir_err = self.compute_direction_error(pred, gt)

            veh = sample_ids[i]
            veh_id = veh["vehicle_id"]
            t0 = veh["start_time"] + 1

            ax.plot(gt[:, 0], gt[:, 1], 'o-', label='Ground Truth')
            ax.plot(pred[:, 0], pred[:, 1], 'x--', label='Prediction')

            ax.set_title(f"Veh {veh_id} | dir_err={dir_err:.2f}° | input t={t0}-{t0+input_len-1} | pred t={t0+input_len}-{t0+input_len+output_len-1}", fontsize=8)
            ax.axis('equal')

        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper right')

        plt.tight_layout()
        plt.show()