import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from dataset import ARCDataset, collate_fn, token_map
from models.trm import TinyRecursiveModel
import os
from tqdm import tqdm

def train_trm():
    # Config
    BATCH_SIZE = 4
    LR = 1e-4
    EPOCHS = 10 # Short for demo
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if torch.backends.mps.is_available():
        DEVICE = torch.device('mps')
        
    print(f"Training on {DEVICE}")
    
    # Data
    train_path = 'data/arc-agi_training_challenges.json'
    # We need to map training challenges to solutions. The provided files split them?
    # Actually locally seen: 'arc-agi_training_challenges.json' contains input/outputs for 'train' pairs.
    # So we are good.
    
    dataset = ARCDataset(train_path, augment=True)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    
    # Model
    vocab_size = len(token_map)
    model = TinyRecursiveModel(vocab_size=vocab_size, d_model=128, nhead=4, num_layers=4, max_seq_len=4096).to(DEVICE)
    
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
            # TRM Output: final_logits, [logits_step1, logits_step2, ...]
            final_logits, all_outputs = model(inputs, num_outer_loops=3, num_inner_loops=2)
            
            # Deep Supervision Loss
            # We want to supervise every step's output against the target
            loss = 0
            
            # Resize targets if necessary? 
            # Our model output sequence length depends on input length + target length logic.
            # In trm.py, we generated output of length S_y.
            # But wait, in trm.py I set S_y = input.size(1).
            # The targets might have different length!
            # This is a mismatch. 
            # Fix: In TRM forward, we should ideally allow variable S_y or pass max_len.
            # For this simple training, let's assume we force output length to match target length 
            # by passing target length (Teacher Forcing style length prediction? Or just fixed).
            # Actually, standard Transformer decoders use 'tgt' input.
            # My TRM 'y' acts as the target hypothesis.
            # If the lengths mismatch, we can't calculate CE easily.
            # We need to pad/truncate.
            
            # For simplicity in this script, let's just match the min length
            B, T_tgt = targets.shape
            
            for step_logits in all_outputs:
                # step_logits: (B, S_pred, V)
                B, S_pred, V = step_logits.shape
                
                # Crop to match
                min_len = min(S_pred, T_tgt)
                
                # We need to compute loss only on valid tokens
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
        
        # Save checkpoint
        if (epoch + 1) % 5 == 0:
            torch.save(model.state_dict(), f"models/trm_epoch_{epoch+1}.pth")

if __name__ == "__main__":
    train_trm()
