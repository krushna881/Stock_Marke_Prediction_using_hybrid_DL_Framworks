import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np

def train_hybrid_model(model, X_seq_train, X_tab_train, y_ret_train, y_dir_train, 
                       X_seq_val, X_tab_val, y_ret_val, y_dir_val,
                       epochs=50, batch_size=256, lr=1e-3, patience=5):
    """
    Trains the Hybrid DL model with early stopping.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    
    train_ds = TensorDataset(torch.FloatTensor(X_seq_train), torch.FloatTensor(X_tab_train),
                             torch.FloatTensor(y_ret_train), torch.FloatTensor(y_dir_train))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    
    val_ds = TensorDataset(torch.FloatTensor(X_seq_val), torch.FloatTensor(X_tab_val),
                           torch.FloatTensor(y_ret_val), torch.FloatTensor(y_dir_val))
    val_loader = DataLoader(val_ds, batch_size=batch_size)
    
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    
    # Loss functions
    criterion_ret = nn.HuberLoss(delta=1.0) # robust to outliers
    criterion_dir = nn.BCEWithLogitsLoss()
    
    best_val_loss = float('inf')
    patience_counter = 0
    
    print(f"Training on {device}...")
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        
        for seq, tab, ret, dir_ in train_loader:
            seq, tab, ret, dir_ = seq.to(device), tab.to(device), ret.to(device), dir_.to(device)
            
            optimizer.zero_grad()
            pred_ret, pred_dir, pred_var = model(seq, tab)
            
            # Loss = Return Loss + Direction Loss + Variance regularization
            # Heteroscedastic loss for return: (y - y_hat)^2 / (2*sigma^2) + 0.5 * log(sigma^2)
            # We simplify to MSE + BCE here for stability, ignoring variance loss in basic pass
            
            l_ret = criterion_ret(pred_ret, ret)
            l_dir = criterion_dir(pred_dir, dir_)
            
            loss = l_ret + (0.5 * l_dir)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            train_loss += loss.item()
            
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for seq, tab, ret, dir_ in val_loader:
                seq, tab, ret, dir_ = seq.to(device), tab.to(device), ret.to(device), dir_.to(device)
                pred_ret, pred_dir, _ = model(seq, tab)
                l_ret = criterion_ret(pred_ret, ret)
                l_dir = criterion_dir(pred_dir, dir_)
                loss = l_ret + (0.5 * l_dir)
                val_loss += loss.item()
                
        train_loss /= len(train_loader)
        val_loss /= len(val_loader)
        
        print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), 'best_model.pth')
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print("Early stopping triggered.")
                break
                
    model.load_state_dict(torch.load('best_model.pth', weights_only=True))
    return model
