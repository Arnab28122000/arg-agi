#!/usr/bin/env python3
"""Test the enhanced inference with temperature sampling"""

import torch
import json
from infer import ARCTransformer, token_map, solve_task

def test_enhanced_inference():
    """Test the enhanced inference with different temperatures"""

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

    print(f"Testing task: {task_id}")
    print(f"Test input shape: {len(task['test'][0]['input'])}x{len(task['test'][0]['input'][0])}")

    # Test with different temperatures
    temperatures = [0.1, 0.5, 1.0, 2.0]

    for temp in temperatures:
        print(f"\n--- Testing with temperature {temp} ---")
        try:
            predicted_output = solve_task(task, model, device='cpu', max_context_length=1000)

            if predicted_output:
                print(f"✓ Generated output shape: {len(predicted_output)}x{len(predicted_output[0])}")
                # Show first few rows
                for i, row in enumerate(predicted_output[:3]):
                    print(f"  Row {i}: {row[:10]}{'...' if len(row) > 10 else ''}")
            else:
                print("✗ Generated empty output")

        except Exception as e:
            print(f"✗ Error with temperature {temp}: {e}")

    print("\n--- Comparison with ground truth ---")
    try:
        with open('data/arc-agi_evaluation_solutions.json', 'r') as f:
            solutions = json.load(f)

        if task_id in solutions:
            ground_truth = solutions[task_id][0]  # Solutions are stored as [grid]
            print(f"Ground truth shape: {len(ground_truth)}x{len(ground_truth[0])}")
            # Show first few rows
            for i, row in enumerate(ground_truth[:3]):
                suffix = '...' if len(row) > 10 else ''
                print(f"  Row {i}: {row[:10]}{suffix}")
        else:
            print("No ground truth available for this task")
    except Exception as e:
        print(f"Could not load ground truth: {e}")

if __name__ == "__main__":
    test_enhanced_inference()
