import torch
from models.trm import TinyRecursiveModel

def test_trm():
    print("Testing TinyRecursiveModel...")
    
    vocab_size = 30 # 0-9 + special
    B, S = 2, 10
    latent_len = 5
    
    model = TinyRecursiveModel(vocab_size=vocab_size, max_seq_len=20, latent_len=latent_len)
    
    # Dummy input
    input_tokens = torch.randint(0, vocab_size, (B, S))
    
    # Forward
    print("Running forward pass...")
    logits, all_outputs = model(input_tokens, num_outer_loops=2, num_inner_loops=3)
    
    # Checks
    print(f"Logits shape: {logits.shape}")
    assert logits.shape == (B, S, vocab_size), f"Expected ({B}, {S}, {vocab_size}), got {logits.shape}"
    
    print(f"Number of outer loop outputs: {len(all_outputs)}")
    assert len(all_outputs) == 2, "Expected 2 outer loop outputs"
    
    print("TRM Test Passed!")

if __name__ == "__main__":
    test_trm()
