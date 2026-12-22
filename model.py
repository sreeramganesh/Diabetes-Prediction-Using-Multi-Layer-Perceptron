import numpy as np


class sigmoidperceptron:
    """
    Sigmoid Single-Layer Perceptron implemented from scratch with NumPy.

    The model has one output neuron:
        z = X @ weight + bias
        output = sigmoid(z)

    Training uses stochastic gradient descent with binary cross-entropy.
    """

    def __init__(self, input_size, random_state=42):
        if input_size <= 0:
            raise ValueError("input_size must be greater than zero.")

        rng = np.random.default_rng(random_state)
        self.weight = rng.normal(0.0, 0.01, size=input_size)
        self.bias = 0.0
        self.loss_history = []

    @staticmethod
    def sigmoid(z):
        """Numerically stable sigmoid activation."""
        z = np.asarray(z, dtype=float)
        z = np.clip(z, -500.0, 500.0)
        return 1.0 / (1.0 + np.exp(-z))

    def predict(self, input_vector):
        """Return the sigmoid score for one feature vector."""
        input_vector = np.asarray(input_vector, dtype=float).reshape(-1)

        if input_vector.size != self.weight.size:
            raise ValueError(
                f"Expected {self.weight.size} features, got {input_vector.size}."
            )

        z = np.dot(self.weight, input_vector) + self.bias
        return float(self.sigmoid(z))

    def predict_proba(self, inputs):
        """Return sigmoid scores for multiple rows."""
        inputs = np.asarray(inputs, dtype=float)

        if inputs.ndim == 1:
            return np.array([self.predict(inputs)])

        if inputs.ndim != 2:
            raise ValueError("inputs must be a 1D or 2D array.")

        return np.array([self.predict(row) for row in inputs], dtype=float)

    def predict_class(self, inputs, threshold=0.5):
        """Convert sigmoid scores into binary class predictions."""
        if not 0.0 < threshold < 1.0:
            raise ValueError("threshold must be between 0 and 1.")

        return (self.predict_proba(inputs) >= threshold).astype(int)

    def fit(self, inputs, targets, learning_rate=0.01, num_epochs=100,
            shuffle=True, random_state=42):
        """
        Train using stochastic gradient descent.

        For sigmoid activation with binary cross-entropy, the derivative
        with respect to the weighted sum simplifies to (prediction - target).
        The update below uses (target - prediction), hence the plus sign.
        """
        inputs = np.asarray(inputs, dtype=float)
        targets = np.asarray(targets, dtype=float).reshape(-1)

        if inputs.ndim != 2:
            raise ValueError("inputs must be a 2D array.")
        if inputs.shape[0] != targets.size:
            raise ValueError("inputs and targets must have the same row count.")
        if inputs.shape[1] != self.weight.size:
            raise ValueError(
                f"Expected {self.weight.size} input features, got {inputs.shape[1]}."
            )
        if not np.isin(targets, [0.0, 1.0]).all():
            raise ValueError("targets must contain only 0 and 1.")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be greater than zero.")
        if num_epochs <= 0:
            raise ValueError("num_epochs must be greater than zero.")
        if inputs.shape[0] == 0:
            raise ValueError("Training data cannot be empty.")

        rng = np.random.default_rng(random_state)
        self.loss_history = []
        epsilon = 1e-12

        for _ in range(num_epochs):
            indices = np.arange(inputs.shape[0])
            if shuffle:
                rng.shuffle(indices)

            for index in indices:
                input_vector = inputs[index]
                target = targets[index]

                prediction = self.predict(input_vector)

                # BCE + sigmoid gradient: dL/dz = prediction - target.
                # This equivalent update direction is target - prediction.
                delta = target - prediction

                self.weight += learning_rate * delta * input_vector
                self.bias += learning_rate * delta

            epoch_scores = self.predict_proba(inputs)
            epoch_scores = np.clip(epoch_scores, epsilon, 1.0 - epsilon)

            loss = -np.mean(
                targets * np.log(epoch_scores)
                + (1.0 - targets) * np.log(1.0 - epoch_scores)
            )
            self.loss_history.append(float(loss))

        return self.loss_history

    def evaluate(self, inputs, targets, threshold=0.5):
        """Return classification accuracy."""
        predictions = self.predict_class(inputs, threshold=threshold)
        targets = np.asarray(targets, dtype=int).reshape(-1)

        if predictions.size != targets.size:
            raise ValueError("inputs and targets must have the same row count.")

        return float(np.mean(predictions == targets))
