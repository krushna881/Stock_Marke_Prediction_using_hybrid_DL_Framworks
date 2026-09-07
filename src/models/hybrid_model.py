import torch
import torch.nn as nn
import torch.nn.functional as F

class HybridQuantModel(nn.Module):
    """
    Hybrid Deep Learning Quant Model.
    Combines sequential OHLCV+momentum via GRU and static/tabular features via MLP,
    fused with market regime attention.
    """
    def __init__(self, seq_features: int, tab_features: int, hidden_size: int = 64):
        super().__init__()
        
        # Temporal Sequence Branch (GRU + Attention)
        self.gru = nn.GRU(input_size=seq_features, hidden_size=hidden_size, 
                          num_layers=2, batch_first=True, bidirectional=True)
        # Self attention over sequence
        self.attn = nn.Linear(hidden_size * 2, 1)
        
        # Tabular / Static Feature Branch (MLP)
        self.mlp_tab = nn.Sequential(
            nn.Linear(tab_features, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_size, hidden_size)
        )
        
        # Fusion Layer
        fusion_dim = (hidden_size * 2) + hidden_size
        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim, hidden_size),
            nn.GELU(),
            nn.Dropout(0.2)
        )
        
        # Multi-Task Output Heads
        # 1. Expected Return (Regression)
        self.head_return = nn.Linear(hidden_size, 1)
        
        # 2. Upward Probability (Classification Logits)
        self.head_direction = nn.Linear(hidden_size, 1)
        
        # 3. Uncertainty / Variance estimation (Heteroscedastic aleatoric uncertainty)
        self.head_variance = nn.Sequential(
            nn.Linear(hidden_size, 1),
            nn.Softplus() # Variance must be positive
        )
        
    def forward(self, x_seq, x_tab):
        """
        x_seq: (Batch, SeqLen, SeqFeatures)
        x_tab: (Batch, TabFeatures)
        """
        # Sequence Branch
        out_gru, _ = self.gru(x_seq) # (B, S, 2*H)
        
        # Attention pooling
        attn_weights = F.softmax(self.attn(out_gru), dim=1) # (B, S, 1)
        seq_emb = torch.sum(out_gru * attn_weights, dim=1)  # (B, 2*H)
        
        # Tabular Branch
        tab_emb = self.mlp_tab(x_tab) # (B, H)
        
        # Fusion
        fused = torch.cat([seq_emb, tab_emb], dim=1) # (B, 3*H)
        hidden = self.fusion(fused) # (B, H)
        
        # Heads
        pred_ret = self.head_return(hidden).squeeze(-1)
        pred_dir = self.head_direction(hidden).squeeze(-1)
        pred_var = self.head_variance(hidden).squeeze(-1)
        
        return pred_ret, pred_dir, pred_var
