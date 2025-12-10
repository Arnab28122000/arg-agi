import torch
from models.hrm import HierarchicalReasoningModel

def test_hrm():
    print("Testing HierarchicalReasoningModel...")
    
    vocab_size = 30
    B, S = 2, 10
    state_len_L = 8
    state_len_H = 4
    
    model = HierarchicalReasoningModel(
        vocab_size=vocab_size, 
        max_seq_len=20, 
        state_len_L=state_len_L,
        state_len_H=state_len_H
    )
    
    input_tokens = torch.randint(0, vocab_size, (B, S))
    
    print("Running forward pass...")
    logits, all_preds = model(input_tokens, num_segments=2, steps_per_segment=2)
    
    print(f"Logits shape: {logits.shape}")
    # Expected shape: (B, state_len_L, vocab_size) because we project from z_L
    assert logits.shape == (B, state_len_L, vocab_size), f"Expected ({B}, {state_len_L}, {vocab_size}), got {logits.shape}"
    
    print(f"Number of segment predictions: {len(all_preds)}")
    assert len(all_preds) == 2, "Expected 2 segment predictions"
    
    print("HRM Test Passed!")

if __name__ == "__main__":
    test_hrm()
