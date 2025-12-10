#!/usr/bin/env python3
"""Debug inference to find the exact error"""

import torch
import json
from infer import ARCTransformer, token_map, reverse_token_map, serialize_grid, deserialize_grid

def debug_inference():
    """Debug the inference process step by step"""

    # Load model
    print("Loading model...")
    model = ARCTransformer()
    model.load_state_dict(torch.load('models/arc_transformer_v0.pth', map_location='cpu', weights_only=True))
    model.eval()

    # Load a sample task
    print("Loading sample task...")
    with open('data/arc-agi_evaluation_challenges.json', 'r') as f:
        challenges = json.load(f)

    task_id = list(challenges.keys())[0]
    task = challenges[task_id]

    # Build context
    context = [token_map['<bos>']]
    for pair in task['train']:
        context.extend(serialize_grid(pair['input'], True))
        context.extend(serialize_grid(pair['output'], False))
    context.extend(serialize_grid(task['test'][0]['input'], True))
    context.append(token_map['<output>'])

    # Truncate if needed
    max_context_length = 1000
    if len(context) > max_context_length:
        test_input_tokens = serialize_grid(task['test'][0]['input'], True)
        context = context[:max_context_length - len(test_input_tokens) - 1]
        context.extend(test_input_tokens)
        context.append(token_map['<output>'])

    print(f"Context length: {len(context)}")
    print(f"First 20 context tokens: {context[:20]}")
    print(f"Last 20 context tokens: {context[-20:]}")

    # Manual inference step by step
    device = 'cpu'
    model.to(device)
    input_seq = torch.tensor(context).unsqueeze(0).to(device)
    tgt = torch.tensor([token_map['<bos>']]).unsqueeze(0).to(device)

    print(f"Input sequence shape: {input_seq.shape}")
    print(f"Target shape: {tgt.shape}")

    generated_tokens = []
    max_length = 100

    for i in range(max_length):
        try:
            output = model(input_seq, tgt)
            next_token_logits = output[:, -1, :]
            next_token = torch.argmax(next_token_logits, dim=-1)

            token_id = next_token.item()
            generated_tokens.append(token_id)

            print(f"Step {i}: Generated token {token_id} ({reverse_token_map.get(token_id, 'UNKNOWN')})")

            if token_id == token_map['<eos>']:
                print("Found EOS token, stopping")
                break

            tgt = torch.cat((tgt, next_token.unsqueeze(0)), dim=1)

        except Exception as e:
            print(f"Error at step {i}: {e}")
            break

    print(f"\nGenerated {len(generated_tokens)} tokens")
    print(f"Generated tokens: {generated_tokens}")

    # Try to deserialize
    try:
        grid = deserialize_grid(generated_tokens)
        print(f"Successfully deserialized to grid of shape {len(grid)}x{len(grid[0]) if grid else 0}")
    except Exception as e:
        print(f"Deserialization failed: {e}")
        print("Let's debug the deserialization...")

        # Debug deserialization
        print(f"First 20 generated tokens: {generated_tokens[:20]}")
        for i, token in enumerate(generated_tokens[:50]):
            token_str = reverse_token_map.get(token, f'UNKNOWN({token})')
            print(f"Token {i}: {token} -> {token_str}")

if __name__ == "__main__":
    debug_inference()
