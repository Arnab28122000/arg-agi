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

def infer(model, context_seq, device=None, max_length=1000, temperature=1.0):
    """Enhanced inference with temperature sampling and better error handling"""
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

        generated = []
        for _ in range(max_length):
            output = model(input_seq, tgt)

            # Get logits for the last position
            next_token_logits = output[:, -1, :]

            if temperature > 0:
                # Use temperature sampling
                next_token_logits = next_token_logits / temperature
                probs = torch.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, 1)
            else:
                # Use greedy decoding
                next_token = next_token_logits.argmax(dim=-1)

            token_id = next_token.item()
            generated.append(token_id)

            if token_id == token_map['<eos>']:
                break

            tgt = torch.cat((tgt, next_token.unsqueeze(0)), dim=1)

        return generated

def solve_task(task, model, device=None, max_context_length=1000):
    """Solve a single ARC task using the trained model"""
    context = [token_map['<bos>']]
    for pair in task['train']:
        context.extend(serialize_grid(pair['input'], True))
        context.extend(serialize_grid(pair['output'], False))
    context.extend(serialize_grid(task['test'][0]['input'], True))
    context.append(token_map['<output>'])

    # Truncate context if it's too long
    if len(context) > max_context_length:
        # Keep the beginning and the test input + output token
        test_input_start = len(context) - len(serialize_grid(task['test'][0]['input'], True)) - 1
        context = context[:max_context_length - len(serialize_grid(task['test'][0]['input'], True)) - 1]
        context.extend(serialize_grid(task['test'][0]['input'], True))
        context.append(token_map['<output>'])

    # Try with different temperatures to get better results
    temperatures = [0.1, 0.5, 1.0, 2.0]

    for temp in temperatures:
        try:
            generated = infer(model, context, device=device, temperature=temp, max_length=500)
            grid = deserialize_grid(generated)

            # If we got a reasonable grid (not empty and reasonable size), return it
            if grid and len(grid) > 0 and len(grid[0]) > 0 and len(grid) <= 30 and len(grid[0]) <= 30:
                return grid
        except Exception as e:
            continue

    # If all temperatures failed, return empty grid
    return []

def load_evaluation_data(evaluation_path, solutions_path=None):
    """Load evaluation challenges and optionally solutions"""
    with open(evaluation_path, 'r') as f:
        challenges = json.load(f)

    solutions = None
    if solutions_path:
        with open(solutions_path, 'r') as f:
            solutions = json.load(f)

    return challenges, solutions

def evaluate_model(model_path, evaluation_challenges_path, evaluation_solutions_path=None, device=None):
    """Evaluate the model on evaluation data"""

    # Set device
    if device is None:
        if torch.backends.mps.is_available():
            device = torch.device("mps")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")

    print(f"Using device: {device}")

    # Load model
    print("Loading model...")
    model = ARCTransformer()
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()

    # Load evaluation data
    print("Loading evaluation data...")
    challenges, solutions = load_evaluation_data(evaluation_challenges_path, evaluation_solutions_path)

    # Evaluate
    results = {}
    correct_predictions = 0
    total_predictions = 0

    print("Running inference on evaluation tasks...")
    for task_id, task in tqdm(challenges.items()):
        try:
            predicted_output = solve_task(task, model, device=device, max_context_length=1000)

            results[task_id] = {
                'predicted': predicted_output,
                'input': task['test'][0]['input']
            }

            # Compare with ground truth if solutions are available
            if solutions and task_id in solutions:
                ground_truth = solutions[task_id][0]  # Solutions are stored as [grid]

                # Simple accuracy check (exact match)
                if predicted_output == ground_truth:
                    correct_predictions += 1

                results[task_id]['ground_truth'] = ground_truth
                results[task_id]['correct'] = (predicted_output == ground_truth)

            total_predictions += 1

        except Exception as e:
            print(f"Error processing task {task_id}: {e}")
            results[task_id] = {'error': str(e)}

    # Print results
    if solutions:
        accuracy = correct_predictions / total_predictions if total_predictions > 0 else 0
        print(f"Accuracy: {accuracy:.2%}")
        print(f"Correct predictions: {correct_predictions}/{total_predictions}")

    return results

def save_results(results, output_path):
    """Save evaluation results to JSON file"""
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {output_path}")

if __name__ == "__main__":
    # File paths
    model_path = "/Users/arnabbhattachargya/Desktop/personal_project/arc-agi/models/arc_transformer_v0.pth"
    evaluation_challenges_path = "/Users/arnabbhattachargya/Desktop/personal_project/arc-agi/data/arc-agi_evaluation_challenges.json"
    evaluation_solutions_path = "/Users/arnabbhattachargya/Desktop/personal_project/arc-agi/data/arc-agi_evaluation_solutions.json"
    output_path = "/Users/arnabbhattachargya/Desktop/personal_project/arc-agi/evaluation_results.json"

    # Run evaluation
    results = evaluate_model(
        model_path=model_path,
        evaluation_challenges_path=evaluation_challenges_path,
        evaluation_solutions_path=evaluation_solutions_path
    )

    # Save results
    save_results(results, output_path)

    print("Evaluation completed!")
    print(f"Results saved to: {output_path}")
