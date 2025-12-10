import torch
import torch.nn as nn
from torch.nn import TransformerEncoder, TransformerEncoderLayer

class TinyRecursiveModel(nn.Module):
    def __init__(
        self, 
        vocab_size, 
        d_model=256, 
        nhead=8, 
        num_layers=2, 
        dim_feedforward=1024, 
        max_seq_len=1024, 
        latent_len=64,
        dropout=0.1
    ):
        """
        Tiny Recursive Model (TRM) as described in the report.
        
        Args:
            vocab_size: Size of the token vocabulary.
            d_model: Dimensionality of embeddings and hidden states.
            nhead: Number of attention heads.
            num_layers: Number of layers in the shared Transformer block.
            dim_feedforward: Hidden dimension of FFN.
            max_seq_len: Maximum sequence length for input/output grids.
            latent_len: Length of the latent state sequence 'z'.
        """
        super().__init__()
        
        self.d_model = d_model
        self.latent_len = latent_len
        
        # 1. Embeddings
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = nn.Parameter(torch.randn(max_seq_len + latent_len, d_model)) # Approx size
        
        # Latent State Initialization (Learnable)
        self.z_init = nn.Parameter(torch.randn(1, latent_len, d_model))
        
        # Answer Hypothesis Initialization (Learnable 'Canvas' or <bos>)
        # For simplicity, we'll assume we start with a blank or <bos> filled canvas sequence
        
        # 2. Unified Recursive Core
        # "TRM collapses the reasoning process into a single transformer-based block"
        encoder_layers = TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout, batch_first=True)
        self.transformer = TransformerEncoder(encoder_layers, num_layers)
        
        # 3. Output Head
        # Projects back to vocabulary logic
        self.output_head = nn.Linear(d_model, vocab_size)

    def _get_embeddings(self, tokens):
        # tokens: (B, S)
        return self.embedding(tokens) * math.sqrt(self.d_model)

    def forward(self, input_tokens, target_tokens=None, num_outer_loops=3, num_inner_loops=5):
        """
        Args:
            input_tokens: (B, S_x) Tensor of input grid tokens.
            target_tokens: (B, S_y) Ground truth for training (optional). 
                           If None, we must generate 'y' autoregressively or start with blank.
            num_outer_loops (K): Number of answer refinement steps.
            num_inner_loops (n): Number of latent thought steps per outer step.
            
        Returns:
            final_output_logits: (B, S_y, V)
            all_outputs: List of outputs from each outer loop (for Deep Supervision)
        """
        B = input_tokens.size(0)
        device = input_tokens.device
        
        # Encode Input (x) - This is immutable
        x_emb = self.embedding(input_tokens) # (B, S_x, D)
        
        # Initialize Answer Hypothesis (y)
        # In a real scenario, this might be initialized to <bos>...<eos> or just zeros
        # For this implementation, we'll assume we initialize with a learnable "Mask" token repeated
        # Or if target_tokens is provided (Teacher Forcing?), we might use it differently.
        # Let's assume we start with a "blank" guess.
        # For simplicity, let's use the sequence length of input_tokens as an approximation for output length, 
        # or a fixed max length.
        S_y = input_tokens.size(1) # Assumption: Output roughly same size as input for now
        
        # Initialize y_emb
        # Ideally y is discrete tokens, but to differentiate we might want to keep it continuous?
        # The paper says: y_new = Net(y, z). This implies y is updated.
        # If y is discrete, we rely on argmax.
        y_tokens = torch.zeros(B, S_y, dtype=torch.long, device=device) # Init with 0 (<pad>?)
        y_emb = self.embedding(y_tokens) # (B, S_y, D)
        
        # Initialize Latent State (z)
        z_emb = self.z_init.expand(B, -1, -1) # (B, L, D)
        
        all_outputs = []
        
        # Positional Encodings
        # We need to slice per segment
        S_x = x_emb.size(1)
        # x_pos = self.pos_encoder[:S_x]
        # y_pos = self.pos_encoder[S_x : S_x+S_y]
        # z_pos = self.pos_encoder[S_x+S_y : S_x+S_y+self.latent_len]
        
        # Simplified Positional encoding addition:
        # We'll concatenate [x, y, z] and just use 0..TotalLen positions
        
        
        for k in range(num_outer_loops):
            # --- INNER LOOP (Thinking) ---
            # "The model refines its latent understanding without changing its answer hypothesis."
            # z^(i) = Net(x, y, z^(i-1))
            
            for n in range(num_inner_loops):
                # Construct Input: [x, y, z]
                # Note: y is fixed here.
                
                # Combine
                combined_emb = torch.cat([x_emb, y_emb, z_emb], dim=1) # (B, S_x + S_y + L, D)
                total_len = combined_emb.size(1)
                
                # Add Positional Encoding
                combined_emb = combined_emb + self.pos_encoder[:total_len].unsqueeze(0)
                
                # Run Transformer
                output_emb = self.transformer(combined_emb)
                
                # Extract new z
                # z corresponds to the last 'latent_len' tokens
                z_emb_new = output_emb[:, -self.latent_len:, :]
                
                # Update z (Recurrence)
                z_emb = z_emb_new
                
            # --- OUTER LOOP (Answering) ---
            # "After the latent state has been refined n times... update the answer"
            # y^(new) = Net(y, z^(final))
            # Wait, does it see x? The equation in the text says Net(y, z^final).
            # But surely it needs x to judge correctness? 
            # Text says: "input x... answer y... latent z".
            # "Self-Correction: ... answer y is fed back... consistent with rules implied by x"
            # So x MUST be present. The equation might be simplified.
            
            # We will use the FULL context [x, y, z] again to predict the new y.
            
            combined_emb = torch.cat([x_emb, y_emb, z_emb], dim=1)
            total_len = combined_emb.size(1)
            combined_emb = combined_emb + self.pos_encoder[:total_len].unsqueeze(0)
            
            output_emb = self.transformer(combined_emb)
            
            # Extract features for y
            # y tokens are in the middle: x_len : x_len+y_len
            y_features = output_emb[:, S_x : S_x + S_y, :]
            
            # Project to Logits
            logits = self.output_head(y_features) # (B, S_y, V)
            
            all_outputs.append(logits)
            
            # Update y for next round
            # "The model thinks for n steps, then writes down an improved answer."
            # We take the argmax to get the discrete tokens
            # NOTE: This breaks gradients for y if we don't use Gumbel or if we don't just use the logits.
            # However, standard iterative refinement often does this.
            # For 'resonant alignment', we likely feed the discrete token back in.
            
            with torch.no_grad():
                y_probs = torch.softmax(logits, dim=-1)
                y_tokens_new = torch.argmax(y_probs, dim=-1)
                
            # Re-embed new y
            y_emb = self.embedding(y_tokens_new)
            
        return all_outputs[-1], all_outputs

import math
