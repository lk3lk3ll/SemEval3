import os
import io
import base64
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from classifier_model import SenseClassifier, get_classifier_input

class SenseDataset(Dataset):
    def __init__(self, data_csv_path: str, senses_txt_path: str):
        self.sense_to_idx = {}
        with open(senses_txt_path, 'r', encoding='utf-8') as f:
            for idx, line in enumerate(f):
                sense_id = line.strip('\n').split(';')[0]
                self.sense_to_idx[sense_id] = idx
                
        self.num_classes = len(self.sense_to_idx)
        
        self.data = []
        with open(data_csv_path, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip('\n').split(';')
                if len(parts) == 4:
                    lemma, sense_id, year_str, b64_tensor = parts
                    self.data.append((lemma, sense_id, int(year_str), b64_tensor))
                    
    def __len__(self):
        return len(self.data)
        
    def __getitem__(self, idx):
        lemma, sense_id, year, b64_tensor = self.data[idx]
        
        # Dekodiere den Tensor
        buffer = io.BytesIO(base64.b64decode(b64_tensor))
        emb_tensor = torch.load(buffer, map_location='cpu', weights_only=True)

        # Erstelle One-Hot kodierten Ziel-Tensor
        target_idx = self.sense_to_idx[sense_id]
        target_tensor = torch.zeros(self.num_classes, dtype=torch.float32)
        target_tensor[target_idx] = 1.0
        
        return lemma, get_classifier_input(emb_tensor, year), target_tensor

def main():
    # Parameter
    test_split = 0.2
    batch_size = 128
    num_epochs = 10
    learing_rate = 0.001

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Use device: {device}")

    data_csv_path = "prepared_data.csv"
    
    if not os.path.exists(data_csv_path):
        print(f"Error: {data_csv_path} not found. Use prepare_data.py first.")
        return
        
    dataset = SenseDataset(data_csv_path, "senses.txt")
    
    if len(dataset) == 0:
        print("Error: dataset is empty.")
        return
    
    # Train/Test Split
    test_size = int(len(dataset) * test_split)
    train_size = len(dataset) - test_size
    train_dataset, test_dataset = random_split(dataset, [train_size, test_size])
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    num_classes = dataset.num_classes
    
    print(f"Train dataset size: {train_size}, test dataset size: {test_size}")
    
    # Modell initialisieren
    model = SenseClassifier().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learing_rate)

    print(f"Input dim: {model.input_dim}, number of classes: {model.num_classes}")

    start_time = time.time()
    
    # Training Loop
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for _, (_, inputs, targets) in enumerate(train_loader):
            inputs, targets = inputs.to(device), targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            
        # Evaluation
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for lemmas, inputs, targets in test_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = torch.exp(model(inputs)) * model.get_lemmas_mask(lemmas).to(device)
                
                _, predicted = torch.max(outputs.data, 1)
                _, target_indices = torch.max(targets.data, 1)
                total += targets.size(0)
                correct += (predicted == target_indices).sum().item()
                
        test_acc = 100 * correct / total if total > 0 else 0
        elapsed_time = time.time() - start_time
        
        print(f"Epoch [{epoch+1}/{num_epochs}] "
              f"elapsed time: {elapsed_time:.2f}s - "
              f"train loss: {running_loss/len(train_loader):.4f} - test_acc: {test_acc:.2f}%")

    model.save()

if __name__ == "__main__":
    main()
