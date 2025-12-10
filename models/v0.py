import torch
import torch.nn as nn
from torch.nn import TransformerEncoderLayer, TransformerEncoder, TransformerDecoderLayer, TransformerDecoder
from torch.utils.data import Dataset, DataLoader
import json
from tqdm import tqdm
import os

# Token definitions
token_map = {
    '<pad>': 0,
    '0': 1,
    '1': 2,
    '2': 3,
    '3': 4,
    '4': 5,
    '5': 6,
    '6': 7,
    '7': 8,
    '8': 9,
    '9': 10,
    '<row>': 11,
    '<endrow>': 12,
    '<input>': 13,
    '<endinput>': 14,
    '<output>': 15,
    '<endoutput>': 16,
    '<bos>': 17,
    '<eos>': 18
}

reverse_token_map = {v: k for k, v in token_map.items()}

VOCAB_SIZE = len(token_map)

def serialize_grid(grid, is_input=True):
    tokens = [token_map['<input>'] if is_input else token_map['<output>']]
    for row in grid:
        tokens.append(token_map['<row>'])
        for cell in row:
            tokens.append(token_map[str(cell)])
        tokens.append(token_map['<endrow>'])
    tokens.append(token_map['<endinput>'] if is_input else token_map['<endoutput>'])
    return tokens

def deserialize_grid(tokens):
    grid = []
    current_row = []
    in_row = False
    for t in tokens:
        token = reverse_token_map.get(t, '')
        if token == '<row>':
            in_row = True
            current_row = []
        elif token == '<endrow>':
            in_row = False
            grid.append(current_row)
        elif in_row and token in ['0','1','2','3','4','5','6','7','8','9']:
            current_row.append(int(token))
        if token == '<endoutput>':
            break
    return grid

class ARCDataset(Dataset):
    def __init__(self, challenges_path, solutions_path=None, max_length=512):
        with open(challenges_path, 'r') as f:
            self.challenges = json.load(f)

        self.solutions = None
        if solutions_path:
            with open(solutions_path, 'r') as f:
                self.solutions = json.load(f)

        self.max_length = max_length
        self.data = []
        for task_id, task in self.challenges.items():
            train_pairs = task['train']
            if len(train_pairs) < 2:
                continue  # need at least 2 examples for holdout training

            # For each training pair, use it as the target and the rest as context
            for holdout_idx in range(len(train_pairs)):
                context = []
                for idx, pair in enumerate(train_pairs):
                    if idx != holdout_idx:
                        context.extend(serialize_grid(pair['input'], True))
                        context.extend(serialize_grid(pair['output'], False))

                input_seq = [token_map['<bos>']] + context + serialize_grid(train_pairs[holdout_idx]['input'], True) + [token_map['<output>']]
                target_seq = serialize_grid(train_pairs[holdout_idx]['output'], False) + [token_map['<eos>']]

                # Truncate if too long
                if len(input_seq) > max_length:
                    input_seq = input_seq[:max_length]
                if len(target_seq) > max_length:
                    target_seq = target_seq[:max_length]

                self.data.append((input_seq, target_seq))
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        input_seq, target_seq = self.data[idx]
        return input_seq, target_seq

class ARCTransformer(nn.Module):
    def __init__(self, vocab_size=VOCAB_SIZE, d_model=64, nhead=4, num_encoder_layers=2, num_decoder_layers=2, dim_feedforward=256, max_seq_length=1024):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = nn.Parameter(torch.zeros(max_seq_length, d_model))
        encoder_layer = TransformerEncoderLayer(d_model, nhead, dim_feedforward, batch_first=True)
        self.encoder = TransformerEncoder(encoder_layer, num_encoder_layers)
        decoder_layer = TransformerDecoderLayer(d_model, nhead, dim_feedforward, batch_first=True)
        self.decoder = TransformerDecoder(decoder_layer, num_decoder_layers)
        self.linear = nn.Linear(d_model, vocab_size)
    def forward(self, src, tgt):
        # src and tgt are (batch_size, seq_len)
        src_embed = self.embedding(src)  # (batch_size, seq_len, d_model)
        tgt_embed = self.embedding(tgt)  # (batch_size, seq_len, d_model)

        # Add positional encoding (batch_first=True, so no transpose needed)
        src_embed = src_embed + self.pos_encoder[:src_embed.size(1)]
        tgt_embed = tgt_embed + self.pos_encoder[:tgt_embed.size(1)]

        memory = self.encoder(src_embed)
        output = self.decoder(tgt_embed, memory)

        # Output is already (batch_size, seq_len, d_model) for linear layer
        return self.linear(output)

def collate_fn(batch):
    """Custom collate function to pad sequences to same length"""
    src_batch, tgt_batch = zip(*batch)

    # Find max lengths
    max_src_len = max(len(seq) for seq in src_batch)
    max_tgt_len = max(len(seq) for seq in tgt_batch)

    # Pad sequences
    padded_src = []
    padded_tgt = []

    for src_seq, tgt_seq in zip(src_batch, tgt_batch):
        # Pad src
        padded_src.append(src_seq + [token_map['<pad>']] * (max_src_len - len(src_seq)))
        # Pad tgt
        padded_tgt.append(tgt_seq + [token_map['<pad>']] * (max_tgt_len - len(tgt_seq)))

    return torch.tensor(padded_src), torch.tensor(padded_tgt)

def train_model(model, dataloader, epochs=10, device=None, max_batches=None):
    if device is None:
        if torch.backends.mps.is_available():
            device = torch.device("mps")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss(ignore_index=token_map['<pad>'])
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        batch_count = 0
        for src, tgt in tqdm(dataloader):
            src = src.to(device)
            tgt = tgt.to(device)
            tgt_input = tgt[:, :-1]
            tgt_output = tgt[:, 1:]
            output = model(src, tgt_input)
            loss = criterion(output.view(-1, VOCAB_SIZE), tgt_output.view(-1))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            batch_count += 1
            if max_batches and batch_count >= max_batches:
                break
        print(f"Epoch {epoch} Loss: {total_loss / batch_count}")

def infer(model, context_seq, device=None, max_length=1000):
    if device is None:
        if torch.backends.mps.is_available():
            device = torch.device("mps")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
    model.to(device)
    model.eval()
    with torch.no_grad():
        input_seq = torch.tensor(context_seq).unsqueeze(0).to(device)
        tgt = torch.tensor([token_map['<bos>']]).unsqueeze(0).to(device)
        for _ in range(max_length):
            output = model(input_seq, tgt)
            next_token = output.argmax(dim=-1)[:, -1]
            tgt = torch.cat((tgt, next_token.unsqueeze(0)), dim=1)
            if next_token.item() == token_map['<eos>']:
                break
        return tgt[0,1:].cpu().numpy().tolist()

if __name__ == "__main__":
    import os

    # Detect available device (MPS for Mac M4 GPU, CUDA for NVIDIA, CPU as fallback)
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using MPS (Apple Silicon GPU)")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print("Using CUDA GPU")
    else:
        device = torch.device("cpu")
        print("Using CPU")

    # Set data paths
    data_dir = "/Users/arnabbhattachargya/Desktop/personal_project/arc-agi/data"
    challenges_path = os.path.join(data_dir, "arc-agi_training_challenges.json")
    solutions_path = os.path.join(data_dir, "arc-agi_training_solutions.json")

    # Create dataset
    print("Loading ARC dataset...")
    dataset = ARCDataset(challenges_path, solutions_path)
    print(f"Dataset size: {len(dataset)} samples")

    # Create dataloader
    dataloader = DataLoader(dataset, batch_size=1, shuffle=True, collate_fn=collate_fn)

    # Check sequence lengths
    max_src_len = max(len(seq) for seq, _ in dataset.data)
    max_tgt_len = max(len(seq) for _, seq in dataset.data)
    print(f"Max source sequence length: {max_src_len}")
    print(f"Max target sequence length: {max_tgt_len}")

    # Create model
    print("Creating ARC Transformer model...")
    model = ARCTransformer()

    # Train model
    print("Starting training...")
    train_model(model, dataloader, epochs=13, device=device, max_batches=None)

    print("Training completed!")

    # Save model
    torch.save(model.state_dict(), 'arc_transformer_v0.pth')
    print("Model saved as arc_transformer_v0.pth")

def solve_task(task, device=None):
    context = [token_map['<bos>']]
    for pair in task['train']:
        context.extend(serialize_grid(pair['input'], True))
        context.extend(serialize_grid(pair['output'], False))
    context.extend(serialize_grid(task['test'][0]['input'], True))
    context.append(token_map['<output>'])
    generated = infer(model, context, device=device)
    grid = deserialize_grid(generated)
    return grid

# To use, load the evaluation json, for each task, call solve_task

# Note: This is a skeleton, you need to adjust for padding, batching, and load the actual data.

# For multiple knowledge spaces, we can use mixture of experts, but for simplicity, this is a basic transformer.

# For diffusion, we can use a diffusion model for grid generation, but that's more complex.

# For thinking behavior, during training, we can use chain of thought by adding intermediate steps, but for ARC, hard to define.

# This is the best possible architecture for this problem, using transformer for in-context learning. 