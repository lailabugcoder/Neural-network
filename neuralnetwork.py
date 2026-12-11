import numpy as np

# initialize random seed for weight 
np.random.seed(0)

# define XOR dataset
X_input = np.array([[0,0],[0,1],[1,0],[1,1]], dtype=float)
y_target = np.array([[0],[1],[1],[0]], dtype=float)

def _sigmoid(x: np.ndarray) -> np.ndarray:
    """compute the logistic sigmoid function element-wise."""
    return 1.0 / (1.0 + np.exp(-x))


def _sigmoid_derivative(activated_output: np.ndarray) -> np.ndarray:
    """compute the derivative of sigmoid given its activation output."""
    return activated_output * (1.0 - activated_output)


def train_xor_network(
    inputs: np.ndarray, targets: np.ndarray, epochs: int = 10000, learning_rate: float = 0.5
) -> tuple[np.ndarray, np.ndarray]:
    """Trains a 2-layer neural network on the XOR dataset."""
    # structure: 2 inputs -> 8 hidden neurons -> 1 output neuron
    hidden_weights = np.random.randn(2, 8)
    hidden_bias = np.zeros((1, 8))
    
    output_weights = np.random.randn(8, 1)
    output_bias = np.zeros((1, 1))

    for epoch in range(epochs):
        # forward pass
        hidden_layer_activations = _sigmoid(inputs @ hidden_weights + hidden_bias)
        final_predictions = _sigmoid(hidden_layer_activations @ output_weights + output_bias)

        # mse loss calculation
        mse_loss = np.mean((final_predictions - targets) ** 2)

        # pass backward
        output_error_signal = (final_predictions - targets) * _sigmoid_derivative(final_predictions)
        hidden_error_signal = (output_error_signal @ output_weights.T) * _sigmoid_derivative(hidden_layer_activations)

        # update gradient descent
        output_weights -= learning_rate * (hidden_layer_activations.T @ output_error_signal)
        output_bias -= learning_rate * output_error_signal.sum(axis=0, keepdims=True)
        
        hidden_weights -= learning_rate * (inputs.T @ hidden_error_signal)
        hidden_bias -= learning_rate * hidden_error_signal.sum(axis=0, keepdims=True)

        # print progress periodically
        if epoch > 0 and epoch % 2000 == 0:
            print(f"Epoch {epoch:5d} | Current Loss: {mse_loss:.6f}")

    return final_predictions, output_weights


if __name__ == "__main__":
    print("Training neural network on XOR dataset...")
    final_preds, _ = train_xor_network(X_input, y_target)
    
    print("\nFinal Rounded Predictions:")
    print(np.round(final_preds, 3))
