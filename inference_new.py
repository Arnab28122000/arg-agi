import torch
from models.trm import TinyRecursiveModel
from models.hrm import HierarchicalReasoningModel
from dataset import serialize_grid, token_map
import numpy as np

def deserialize_grid(tokens):
    # Simple grid decoder
    reverse_map = {v: k for k, v in token_map.items()}
    grid = []
    row = []
    
    for t in tokens:
        if isinstance(t, torch.Tensor):
            t = t.item()
        token = reverse_map.get(t, '')
        
        if token == '<row>':
            row = []
        elif token == '<endrow>':
            grid.append(row)
        elif token in ['0','1','2','3','4','5','6','7','8','9']:
            row.append(int(token))
        elif token == '<eos>' or token == '<endoutput>':
            break
            
    return grid

def predict_trm(model, input_grid, device):
    model.eval()
    
    # Serialize input
    input_tokens = [token_map['<bos>'], token_map['<input>']] + \
                   serialize_grid(input_grid) + \
                   [token_map['<endinput>'], token_map['<output>']]
    
    input_tensor = torch.tensor(input_tokens, dtype=torch.long).unsqueeze(0).to(device)
    
    with torch.no_grad():
        final_logits, _ = model(input_tensor, num_outer_loops=5)
        
    # Greedy decode
    probs = torch.softmax(final_logits, dim=-1)
    preds = torch.argmax(probs, dim=-1) # (1, S)
    
    return deserialize_grid(preds[0])

def predict_hrm(model, input_grid, device):
    model.eval()
    
    input_tokens = [token_map['<bos>'], token_map['<input>']] + \
                   serialize_grid(input_grid) + \
                   [token_map['<endinput>'], token_map['<output>']]
    
    input_tensor = torch.tensor(input_tokens, dtype=torch.long).unsqueeze(0).to(device)
    
    with torch.no_grad():
        final_logits, _ = model(input_tensor, num_segments=5)
        
    probs = torch.softmax(final_logits, dim=-1)
    preds = torch.argmax(probs, dim=-1)
    
    return deserialize_grid(preds[0])

if __name__ == "__main__":
    # Example usage
    device = torch.device('cpu')
    if torch.backends.mps.is_available():
        device = torch.device('mps')
    elif torch.cuda.is_available():
        device = torch.device('cuda')
        
    print("Loading TRM...")
    # Initialize empty model (assuming trained weights exist)
    trm_model = TinyRecursiveModel(len(token_map), d_model=128).to(device)
    # trm_model.load_state_dict(torch.load('models/trm_epoch_5.pth'))
    
    sample_grid = [[0, 1, 0], [1, 1, 1], [0, 1, 0]]
    print(f"Input: {sample_grid}")
    
    out = predict_trm(trm_model, sample_grid, device)
    print(f"TRM Output: {out}")
