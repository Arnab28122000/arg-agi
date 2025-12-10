import json
import torch
from torch.utils.data import Dataset
import numpy as np
import random

# Common token definitions (must match infer.py/models)
token_map = {
    '<pad>': 0,
    '0': 1, '1': 2, '2': 3, '3': 4, '4': 5,
    '5': 6, '6': 7, '7': 8, '8': 9, '9': 10,
    '<row>': 11,
    '<endrow>': 12,
    '<input>': 13,
    '<endinput>': 14,
    '<output>': 15,
    '<endoutput>': 16,
    '<bos>': 17,
    '<eos>': 18
} # Size 19

def serialize_grid(grid):
    # grid is list of lists
    tokens = []
    for row in grid:
        tokens.append(token_map['<row>'])
        for cell in row:
            tokens.append(token_map[str(cell)])
        tokens.append(token_map['<endrow>'])
    return tokens

class ARCDataset(Dataset):
    def __init__(self, data_path, mode='train', augment=True):
        """
        Args:
            data_path: Path to JSON file (e.g., training_challenges.json)
            mode: 'train' or 'test'. 
                  If 'train', iterates over all (input, output) pairs in 'train' and 'test' blocks of the JSON tasks.
            augment: Whether to apply geometric augmentations (flip/rotate).
        """
        with open(data_path, 'r') as f:
            self.data = json.load(f)
            
        self.samples = []
        self.augment = augment
        
        # Flatten structure: List of (input_grid, output_grid)
        for task_id, task in self.data.items():
            # For training, we can use both 'train' and 'test' examples as supervised pairs
            # (Assuming we have solutions for 'test' if it's training data, or we just rely on 'train' section)
            
            # The structure is task['train'] -> list of pairs
            # task['test'] -> list of inputs (solutions separate? typically yes for eval)
            # But for "arc-agi_training_challenges.json", it usually has solutions in separate file?
            # Actually, standard ARC loader often pairs them.
            # Let's check the loaded JSON locally. 
            # The preview showed: "train": [...], "test": [...]
            # We will use 'train' pairs for training.
            
            for pair in task['train']:
                self.samples.append(pair)
            
            # Note: For strict training, we might only use 'train' pairs. 
            # If we had the solutions for 'test' pairs (from solutions.json), we could add them.
            # For now, just 'train' pairs.

    def __len__(self):
        return len(self.samples)

    def augment_pair(self, input_grid, output_grid):
        # Convert to numpy for easy manipulation
        i_np = np.array(input_grid)
        o_np = np.array(output_grid)
        
        # Random rotation (0, 90, 180, 270)
        k = random.randint(0, 3)
        i_np = np.rot90(i_np, k)
        o_np = np.rot90(o_np, k)
        
        # Random flip (horizontal)
        if random.random() > 0.5:
            i_np = np.fliplr(i_np)
            o_np = np.fliplr(o_np)
            
        # Random flip (vertical)
        if random.random() > 0.5:
            i_np = np.flipud(i_np)
            o_np = np.flipud(o_np)
            
        return i_np.tolist(), o_np.tolist()

    def __getitem__(self, idx):
        pair = self.samples[idx]
        input_grid = pair['input']
        output_grid = pair['output']
        
        if self.augment:
            input_grid, output_grid = self.augment_pair(input_grid, output_grid)
            
        # Serialize
        # Input format: <bos> <input> [grid] <endinput> <output>
        # Output format: [grid] <endoutput> <eos>
        
        input_tokens = [token_map['<bos>'], token_map['<input>']] + \
                       serialize_grid(input_grid) + \
                       [token_map['<endinput>'], token_map['<output>']]
                       
        target_tokens = serialize_grid(output_grid) + \
                        [token_map['<endoutput>'], token_map['<eos>']]
        
        return torch.tensor(input_tokens, dtype=torch.long), torch.tensor(target_tokens, dtype=torch.long)

def collate_fn(batch):
    # Batch is list of (input_tensor, target_tensor)
    inputs, targets = zip(*batch)
    
    # Pad inputs
    # Use torch.nn.utils.rnn.pad_sequence
    inputs_padded = torch.nn.utils.rnn.pad_sequence(inputs, batch_first=True, padding_value=token_map['<pad>'])
    targets_padded = torch.nn.utils.rnn.pad_sequence(targets, batch_first=True, padding_value=token_map['<pad>'])
    
    # Masks (optional, simple padding mask is assumed by 0)
    
    return inputs_padded, targets_padded
