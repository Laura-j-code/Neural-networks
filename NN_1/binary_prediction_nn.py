import torch
import torch.nn as nn
import torch.optim as optim

# ==========================================
# 1. Dataset Preparation (Supervised Learning)
# ==========================================
# We'll use a simple XOR logic gate problem. 
# It's a classic example of non-linear binary classification.
# Input features (X): typically 2D points (x1, x2)
X = torch.tensor([[0.0, 0.0],
                  [0.0, 1.0],
                  [1.0, 0.0],
                  [1.0, 1.0]])

# Ground truth labels (y): binary targets (0 or 1)
y = torch.tensor([[0.0],
                  [1.0],
                  [1.0],
                  [0.0]])

# ==========================================
# 2. Neural Network Architecture
# ==========================================
class BinaryClassifierNN(nn.Module):
    def __init__(self):
        super(BinaryClassifierNN, self).__init__()
        # First layer (Hidden Layer): 2 input features -> 4 hidden neurons
        self.layer1 = nn.Linear(2, 4)
        # Non-linear activation function
        self.relu = nn.ReLU()
        # Second layer (Output Layer): 4 hidden neurons -> 1 output neuron
        self.layer2 = nn.Linear(4, 1)
        # Sigmoid activation to squash output between 0 and 1 (interpretable as a probability)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = self.layer1(x)
        out = self.relu(out)
        out = self.layer2(out)
        out = self.sigmoid(out)
        return out

# Initialize the model
model = BinaryClassifierNN()

# ==========================================
# 3. Loss Function and Optimizer
# ==========================================
# Binary Cross Entropy Loss is the standard loss function for binary classification
criterion = nn.BCELoss() 

# Stochastic Gradient Descent (SGD) optimizer
optimizer = optim.SGD(model.parameters(), lr=0.1)

# ==========================================
# 4. Training Loop (Supervised Learning)
# ==========================================
epochs = 5000
print("Starting training...")
for epoch in range(epochs):
    # Forward Pass: Predict outputs based on inputs
    predictions = model(X)
    
    # Compute the error/loss between predictions and true labels (y)
    loss = criterion(predictions, y)
    
    # Backward Pass and Optimization:
    # 1. Clear out previous gradients
    optimizer.zero_grad()
    # 2. Compute gradients (backpropagation)
    loss.backward()
    # 3. Update the weights
    optimizer.step()
    
    # Print progress every 1000 epochs
    if (epoch + 1) % 1000 == 0:
        print(f'Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}')

# ==========================================
# 5. Evaluation / Prediction
# ==========================================
print("\nEvaluation after training:")
model.eval() # Set the model to evaluation mode
with torch.no_grad(): # Disable gradient computation for inference
    final_predictions = model(X)
    
    # A prediction >= 0.5 is class 1, otherwise class 0
    predicted_classes = (final_predictions >= 0.5).float()
    
    for i in range(len(X)):
        features = X[i].tolist()
        true_label = int(y[i].item())
        pred_label = int(predicted_classes[i].item())
        probability = final_predictions[i].item()
        
        print(f"Input: {features} | True Label: {true_label} | Predicted Label: {pred_label} (Probability: {probability:.4f})")
