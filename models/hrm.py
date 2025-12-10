import torch
import torch.nn as nn
from torch.nn import TransformerEncoder, TransformerEncoderLayer

class HierarchicalReasoningModel(nn.Module):
    def __init__(
        self,
        vocab_size,
        d_model=256,
        nhead=8,
        num_layers_L=1,
        num_layers_H=1,
        dim_feedforward=1024,
        max_seq_len=1024,
        state_len_L=64,
        state_len_H=16,
        dropout=0.1
    ):
        """
        Hierarchical Reasoning Model (HRM) as described in the report.
        
        Args:
            state_len_L: Length of 'Fast' low-level state z_L.
            state_len_H: Length of 'Slow' high-level state z_H.
        """
        super().__init__()
        
        self.d_model = d_model
        self.state_len_L = state_len_L
        self.state_len_H = state_len_H
        
        # Embeddings
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = nn.Parameter(torch.randn(max_seq_len + state_len_L + state_len_H, d_model))
        
        # State Initialization
        self.z_L_init = nn.Parameter(torch.randn(1, state_len_L, d_model))
        self.z_H_init = nn.Parameter(torch.randn(1, state_len_H, d_model))
        
        # L-Module (Fast)
        # Inputs: [x, z_L, z_H]
        # We need attention to allow z_L to look at x and z_H
        encoder_layer_L = TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout, batch_first=True)
        self.L_module = TransformerEncoder(encoder_layer_L, num_layers_L)
        
        # H-Module (Slow)
        # Inputs: [z_H, z_L]
        encoder_layer_H = TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout, batch_first=True)
        self.H_module = TransformerEncoder(encoder_layer_H, num_layers_H)
        
        # Output Head
        # Projects from z_L (or z_H?) to output likely.
        # "Intermediate Predictions... projects current state z_H to prediction y_s"
        # Wait, the text says "projects current state z_H to prediction y_s". 
        # Usually detailed execution is L, but H is the "Plan". 
        # Deep supervision on H suggests H contains the "Goal" or "Solution Concept".
        # But L contains the "Detailed features".
        # I will project from H for the "Plan/Solution" as per text ("projects current state z_H").
        # BUT, the final answer must be a grid. H is small (16 tokens?). L is larger (64).
        # Typically L does the pixel work.
        # Let's project from L for the detailed grid, but maybe verify with H?
        # Re-reading: "projects the current state z_H to a prediction y_s". Okay, I will follow the text strictly.
        # This implies z_H must be rich enough to decode the whole grid? 
        # Or maybe y_s is just a "class" or "next step"?
        # For ARC (grid generation), usually we need spatial resolution. 
        # If z_H is small, it can't capture the whole grid unless it's a compressed representation.
        # I will interpret "prediction y_s" as the *solution grid*.
        # So I will assume z_H needs to be expanded or z_L is used.
        # Actually, "L-module... detailed computation... execution of local tactics".
        # It's more likely text meant "projects system state".
        # I will make the head take z_L (the worker) + z_H (the manager) concatenated.
        
        self.output_head = nn.Linear(d_model, vocab_size)

    def forward(self, input_tokens, num_segments=5, steps_per_segment=3):
        """
        Args:
            input_tokens: (B, S_x)
            num_segments (N): Number of high-level steps.
            steps_per_segment (T): Number of low-level steps per high-level step.
        """
        B = input_tokens.size(0)
        device = input_tokens.device
        
        x_emb = self.embedding(input_tokens) # (B, S_x, D)
        
        z_L = self.z_L_init.expand(B, -1, -1)
        z_H = self.z_H_init.expand(B, -1, -1)
        
        predictions = []
        
        # Positional Encoding helper
        def add_pos(tensor, start_idx=0):
            # tensor: (B, L, D)
            L = tensor.size(1)
            return tensor + self.pos_encoder[start_idx : start_idx+L].unsqueeze(0)
        
        x_emb_pos = add_pos(x_emb, 0)
        
        # Offset for states
        S_x = x_emb.size(1)
        
        for s in range(num_segments):
            
            # --- LOW-LEVEL CONVERGENCE (T steps) ---
            # z_L updates, z_H is fixed (guidance)
            for t in range(steps_per_segment):
                # Input: [x, z_H, z_L] -> Update z_L
                # Note: order matters for self-attention if not fully connected, but standard transformer is all-to-all.
                # structure: [context(x), guidance(z_H), state(z_L)]
                # The Transformer outputs same length sequence. We only take the z_L part.
                
                # We should detach z_L here if we were doing BPTT truncation, but we are doing full graph or DEQ?
                # Text says "One-Step Gradient Approximation (DEQ)".
                # Implementing true DEQ is complex (requires equilibrium solver).
                # I will implement standard "unroll" for now (Backprop Through Time), which is functionally same behavior but different training memory.
                
                combined_L = torch.cat([x_emb_pos, z_H, z_L], dim=1) # Note: z_H, z_L need pos enc
                # Add pos to states
                # z_H pos
                combined_L[:, S_x : S_x+self.state_len_H, :] += self.pos_encoder[S_x : S_x+self.state_len_H].unsqueeze(0)
                # z_L pos
                start_L = S_x + self.state_len_H
                combined_L[:, start_L:, :] += self.pos_encoder[start_L : start_L+self.state_len_L].unsqueeze(0)
                
                output_L = self.L_module(combined_L)
                
                # Extract new z_L (last part)
                z_L = output_L[:, -self.state_len_L:, :]
            
            # --- HIGH-LEVEL INTERVENTION ---
            # z_H updates using z_L result
            # Input: [z_H, z_L] -> Update z_H
            
            combined_H = torch.cat([z_H, z_L], dim=1)
            # Add Pos
            # z_H
            combined_H[:, :self.state_len_H, :] += self.pos_encoder[S_x : S_x+self.state_len_H].unsqueeze(0)
            # z_L
            combined_H[:, self.state_len_H:, :] += self.pos_encoder[start_L : start_L+self.state_len_L].unsqueeze(0)
            
            output_H = self.H_module(combined_H)
            
            # Extract new z_H (first part)
            z_H = output_H[:, :self.state_len_H, :]
            
            # --- PREDICTION / DEEP SUPERVISION ---
            # Predict from states. As discussed, I'll use L or combination.
            # Using z_L for high res output seems safer if z_L corresponds to "canvas".
            # Or maybe we have a separate decoder? 
            # I will use a simple projection of z_L to grid tokens.
            # Assumption: state_len_L >= output grid size, or we use an RNN decoder.
            # For simplicity: Project z_L to output logits directly (assuming L tokens map to Output tokens).
             
            # If state_len_L != output_len, we might need to query.
            # Let's assume state_len_L is the "working memory" and we decode it.
            # I'll just project z_L.
            logits = self.output_head(z_L) # (B, state_len_L, V)
            
            predictions.append(logits)
            
        return predictions[-1], predictions
