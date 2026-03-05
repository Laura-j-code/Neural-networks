import numpy as np

# ==========================================
# 1. Dataset Preparation (Supervised Learning)
# ==========================================
# We'll use the XOR logic gate problem.
# Input features (X): typically 2D points (x1, x2)
X = np.array([[0.0, 0.0],
              [0.0, 1.0],
              [1.0, 0.0],
              [1.0, 1.0]])

# Ground truth labels (y): binary targets (0 or 1)
y = np.array([[0.0],
              [1.0],
              [1.0],
              [0.0]])

# ==========================================
# 2. Neural Network Functions & Architecture
# ==========================================
# Sigmoid activation function to squash output between 0 and 1
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# Derivative of the sigmoid function (used in backpropagation)
def sigmoid_derivative(x):
    return x * (1 - x)

# Initialize network parameters randomly
np.random.seed(42)

# Neural Network Architecture: 2 inputs -> 4 hidden neurons -> 1 output neuron
input_layer_neurons = 2
hidden_layer_neurons = 4
output_neurons = 1

# Weights and biases connecting input layer to hidden layer
weights_hidden = np.random.uniform(size=(input_layer_neurons, hidden_layer_neurons))
bias_hidden = np.random.uniform(size=(1, hidden_layer_neurons))

# Weights and biases connecting hidden layer to output layer
weights_output = np.random.uniform(size=(hidden_layer_neurons, output_neurons))
bias_output = np.random.uniform(size=(1, output_neurons))

# ==========================================
# 3. Training Loop (Supervised Learning)
# ==========================================
epochs = 10000
learning_rate = 0.1

print("Starting training...")
for epoch in range(epochs):
    # --- Forward Pass ---
    # Calculate activations in the hidden layer
    hidden_layer_input = np.dot(X, weights_hidden) + bias_hidden
    hidden_layer_activation = sigmoid(hidden_layer_input)
    
    # Calculate final output
    output_layer_input = np.dot(hidden_layer_activation, weights_output) + bias_output
    predicted_output = sigmoid(output_layer_input)
    
    # Calculate error (True Label - Predicted Output)
    error = y - predicted_output
    
    # --- Backward Pass ---
    # Calculate gradients for the output layer
    d_predicted_output = error * sigmoid_derivative(predicted_output)
    
    # Calculate error contribution from the hidden layer
    error_hidden_layer = d_predicted_output.dot(weights_output.T)
    
    # Calculate gradients for the hidden layer
    d_hidden_layer = error_hidden_layer * sigmoid_derivative(hidden_layer_activation)
    
    # --- Optimization (Updating Weights and Biases) ---
    weights_output += hidden_layer_activation.T.dot(d_predicted_output) * learning_rate
    bias_output += np.sum(d_predicted_output, axis=0, keepdims=True) * learning_rate
    
    weights_hidden += X.T.dot(d_hidden_layer) * learning_rate
    bias_hidden += np.sum(d_hidden_layer, axis=0, keepdims=True) * learning_rate
    
    if (epoch + 1) % 2000 == 0:
        loss = np.mean(np.square(error))
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss:.4f}")

# ==========================================
# 4. Evaluation / Prediction
# ==========================================
print("\nEvaluation after training:")
# Forward Pass with fully trained weights
hidden_layer_activation = sigmoid(np.dot(X, weights_hidden) + bias_hidden)
final_predictions = sigmoid(np.dot(hidden_layer_activation, weights_output) + bias_output)

# A prediction >= 0.5 is predicted as class 1, else class 0
predicted_classes = (final_predictions >= 0.5).astype(int)

for i in range(len(X)):
    features = X[i].tolist()
    true_label = int(y[i][0])
    pred_label = predicted_classes[i][0]
    probability = float(final_predictions[i][0])
    
    print(f"Input: {features} | True Label: {true_label} | Predicted Label: {pred_label} (Probability: {probability:.4f})")
