#!/usr/bin/env python3
"""Simple test script to verify inference works"""

import torch
import json
from infer import ARCTransformer, token_map, serialize_grid, deserialize_grid, solve_task

def test_single_task():
    """Test inference on a single task"""

    # Load model
    print("Loading model...")
    model = ARCTransformer()
    model.load_state_dict(torch.load('models/arc_transformer_v0.pth', map_location='cpu', weights_only=True))
    model.eval()

    # Load a sample task from evaluation data
    print("Loading sample task...")
    with open('data/arc-agi_evaluation_challenges.json', 'r') as f:
        challenges = json.load(f)

    # Get the first task
    task_id = list(challenges.keys())[0]
    task = challenges[task_id]

    print(f"Testing task: {task_id}")
    print(f"Task has {len(task['train'])} training examples")
    print(f"Test input shape: {len(task['test'][0]['input'])}x{len(task['test'][0]['input'][0])}")

    # Run inference using solve_task
    print("Running inference...")
    try:
        predicted_output = solve_task(task, model, device='cpu', max_context_length=1000)
        print(f"Predicted output shape: {len(predicted_output)}x{len(predicted_output[0]) if predicted_output else 0}")
        print("Inference successful!")

        return True

    except Exception as e:
        print(f"Inference failed: {e}")
        return False

if __name__ == "__main__":
    success = test_single_task()
    if success:
        print("\n✓ Test passed! The inference script should work.")
    else:
        print("\n✗ Test failed. There may be issues with the inference logic.")
