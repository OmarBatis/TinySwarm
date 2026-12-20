"""Shared compact drone policy: floating preprocessing, integer neural inference.

The learned policy is trained by imitation, not reinforcement learning. All neural
matrix operations use signed INT8 weights/activations and INT32 accumulators.
The simulator is responsible for dynamics, formation goals and safety filtering.
"""
from pathlib import Path
import numpy as np

FEATURE_SCALES = np.array([6., 6., 6., 3., 3., 3., 2., 2., 2., 4., 4., 4.])
ACCEL_LIMITS = np.array([4., 4., 3.])
KP = 1.0
KD = 1.6


def feature(p, v, goal, vref=None, repulsion=None):
    """Normalize locally available observations; supports arbitrary batch sizes."""
    p, v, goal = np.asarray(p), np.asarray(v), np.asarray(goal)
    vref = np.zeros_like(p) if vref is None else np.asarray(vref)
    repulsion = np.zeros_like(p) if repulsion is None else np.asarray(repulsion)
    return np.clip(np.concatenate((goal-p, v, vref, repulsion), axis=-1)
                   / FEATURE_SCALES, -1., 1.)


def teacher_action(features):
    """Smooth bounded PD + local repulsion controller used as the training teacher."""
    f = np.asarray(features, dtype=np.float64) * FEATURE_SCALES
    a = KP*f[..., :3] + KD*(f[..., 6:9]-f[..., 3:6]) + f[..., 9:12]
    return ACCEL_LIMITS * np.tanh(a / ACCEL_LIMITS)


class Int8Policy:
    def __init__(self, model_path=None):
        path = Path(model_path) if model_path else Path(__file__).parent/'model'/'policy_int8.npz'
        with np.load(path) as data:
            self.weights = [data[f'w{i}'].astype(np.int32) for i in range(3)]
            self.biases = [data[f'b{i}'].astype(np.int32) for i in range(3)]
            self.multipliers = data['multipliers'].astype(np.int64)
            self.shifts = data['shifts'].astype(np.int64)
            self.output_scale = float(data['output_scale'])
            self.parameter_count = int(data['parameter_count'])
            self.payload_bytes = int(data['payload_bytes'])

    @staticmethod
    def quantize_input(features):
        return np.clip(np.rint(np.asarray(features)*127.), -127, 127).astype(np.int8)

    def infer_int8(self, quantized_features):
        """Exact integer arithmetic also implemented in model/tinyswarm_policy.c."""
        x = np.asarray(quantized_features, dtype=np.int8).astype(np.int32)
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            acc = x @ w + b
            shift = int(self.shifts[i])
            q = (acc.astype(np.int64)*self.multipliers[i] + (1 << (shift-1))) >> shift
            x = np.clip(q, 0 if i < 2 else -127, 127).astype(np.int32)
        return x.astype(np.int8)

    def action(self, features):
        q = self.infer_int8(self.quantize_input(features))
        return q.astype(np.float64)*self.output_scale*ACCEL_LIMITS

    __call__ = action


class FloatPolicy:
    def __init__(self, model_path=None):
        path = Path(model_path) if model_path else Path(__file__).parent/'model'/'policy_float.npz'
        with np.load(path) as data:
            self.weights = [data[f'w{i}'] for i in range(3)]
            self.biases = [data[f'b{i}'] for i in range(3)]

    def action(self, features):
        x = np.asarray(features, dtype=np.float64)
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            x = x @ w + b
            if i < 2:
                x = np.maximum(x, 0.)
        return np.clip(x, -1., 1.)*ACCEL_LIMITS

    __call__ = action
