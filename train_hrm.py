import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from dataset import ARCDataset, collate_fn, token_map
from models.hrm import HierarchicalReasoningModel
import os
from tqdm import tqdm

def train_hrm():
    # Config
    BATCH_SIZE = 4
    LR = 1e-4
    EPOCHS = 10
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if torch.backends.mps.is_available():
        DEVICE = torch.device('mps')
        
    print(f"Training HRM on {DEVICE}")
    
    dataset = ARCDataset('data/arc-agi_training_challenges.json', augment=True)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    
    vocab_size = len(token_map)
    # Ensure state_len_L is sufficient for output grid
    # Grids are usually 30x30 max, serialized ~1000 tokens? 
    # The default state_len_L=64 in my code is too small for full grid generation if we project 1:1.
    # I should increase it, or assume it's an embedding sequence that decodes.
    # For this implementation, I'll set it to 256 to handle smaller grids, but aware it's a limit.
    model = HierarchicalReasoningModel(vocab_size=vocab_size, state_len_L=256, d_model=128, max_seq_len=4096).to(DEVICE)
    
    optimizer = optim.AdamW(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss(ignore_index=token_map['<pad>'])
    
    model.train()
    
    for epoch in range(EPOCHS):
        total_loss = 0
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        
        for inputs, targets in pbar:
            inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
            
            optimizer.zero_grad()
            
            # Forward
            # num_segments=3, steps_per_segment=2
            final_pred, all_preds = model(inputs, num_segments=3, steps_per_segment=2)
            
            loss = 0
            B, T_tgt = targets.shape
            
            for step_logits in all_preds:
                # Shape: (B, state_len_L, V)
                B, S_pred, V = step_logits.shape
                
                min_len = min(S_pred, T_tgt)
                
                l = criterion(
                    step_logits[:, :min_len, :].reshape(-1, V),
                    targets[:, :min_len].reshape(-1)
                )
                loss += l
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})
            
        print(f"Epoch {epoch+1} Loss: {total_loss / len(dataloader)}")
        
        if (epoch + 1) % 5 == 0:
            torch.save(model.state_dict(), f"models/hrm_epoch_{epoch+1}.pth")

if __name__ == "__main__":
    train_hrm()
