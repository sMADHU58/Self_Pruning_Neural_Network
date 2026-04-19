import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import math


class PrunableLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super(PrunableLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        self.bias = nn.Parameter(torch.Tensor(out_features))
        
       
        self.gate_scores = nn.Parameter(torch.Tensor(out_features, in_features))
        
        self.reset_parameters()

    def reset_parameters(self):
        
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
       
        nn.init.constant_(self.gate_scores, 2.0)
        
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
       
        gates = torch.sigmoid(self.gate_scores)
        
       
        pruned_weights = self.weight * gates
        
        
        return F.linear(x, pruned_weights, self.bias)


class SelfPruningNet(nn.Module):
    def __init__(self):
        super(SelfPruningNet, self).__init__()
        self.flatten = nn.Flatten()
       
        self.fc1 = PrunableLinear(3072, 256)
        self.fc2 = PrunableLinear(256, 128)
        self.fc3 = PrunableLinear(128, 10)

    def forward(self, x):
        x = self.flatten(x)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


def calculate_sparsity_loss(model):
    """Calculates the L1 norm of all gate values after sigmoid."""
    l1_loss = 0.0
    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates = torch.sigmoid(module.gate_scores)
            l1_loss += torch.sum(gates)
    return l1_loss

def calculate_sparsity_level(model, threshold=1e-2):
    """Calculates the percentage of gates below the threshold."""
    total_weights = 0
    pruned_weights = 0
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, PrunableLinear):
                gates = torch.sigmoid(module.gate_scores)
                total_weights += gates.numel()
                pruned_weights += torch.sum(gates < threshold).item()
                
    return (pruned_weights / total_weights) * 100 if total_weights > 0 else 0

def train_and_evaluate(lambda_val, train_loader, test_loader, epochs=5, device='cpu'):
    print(f"\n--- Training with Lambda (λ) = {lambda_val} ---")
    model = SelfPruningNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    
    model.train()
    for epoch in range(epochs):
        running_loss = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            
            
            cls_loss = criterion(outputs, labels)
            sparsity_loss = calculate_sparsity_loss(model)
            loss = cls_loss + lambda_val * sparsity_loss
            
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            
        print(f"Epoch {epoch+1}/{epochs} - Loss: {running_loss/len(train_loader):.4f}")

   
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    sparsity = calculate_sparsity_level(model)
    
    print(f"Final Test Accuracy: {accuracy:.2f}%")
    print(f"Final Sparsity Level: {sparsity:.2f}%")
    
    return model, accuracy, sparsity


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    
    train_dataset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=128, shuffle=True)

    test_dataset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=128, shuffle=False)

    
    lambdas = [0.0001, 0.001, 0.01]
    results = []
    models = {}

    for lam in lambdas:
        model, acc, sparsity = train_and_evaluate(lam, train_loader, test_loader, epochs=10, device=device)
        results.append((lam, acc, sparsity))
        models[lam] = model

  
    best_lam = 0.001
    best_model = models[best_lam]
    all_gates = []
    
    with torch.no_grad():
        for module in best_model.modules():
            if isinstance(module, PrunableLinear):
                gates = torch.sigmoid(module.gate_scores).cpu().numpy().flatten()
                all_gates.extend(gates)

    plt.figure(figsize=(10, 6))
    plt.hist(all_gates, bins=50, color='blue', alpha=0.7)
    plt.title(f'Distribution of Gate Values (λ = {best_lam})')
    plt.xlabel('Gate Value (0 = Pruned, 1 = Kept)')
    plt.ylabel('Frequency')
    plt.grid(True)
    plt.savefig('gate_distribution.png')
    print("\nGate distribution plot saved as 'gate_distribution.png'")