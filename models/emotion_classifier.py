import torch
import torch.nn as nn
import torch.nn.functional as F
class LinearClassifier(nn.Module):
    def __init__(self, input_dim=1280, hidden_dim=128, num_classes=7, dropout=0.2):
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.dropout = dropout
        self.hidden_dim = hidden_dim

        self.ln0 = nn.LayerNorm(self.input_dim)

        # input → hidden → logits
        self.fc1 = nn.Linear(input_dim, self.hidden_dim)
        self.ln1 = nn.LayerNorm(self.hidden_dim)
        self.fc2 = nn.Linear(self.hidden_dim, num_classes)

        self.dropout_layer = nn.Dropout(dropout)

    def forward(self, z, return_features=False):
        # if z = [B, T, D], mean pooling
        if z.dim() == 3:
            x = torch.mean(z, dim=1)  # [B, D]
        else:
            x = z  # [B, D]

        # LayerNorm + Dropout on input
        x = self.ln0(x)
        x = self.dropout_layer(x)

        # First hidden layer
        x = self.fc1(x)
        x = self.ln1(x)
        x = F.relu(x)
        x = self.dropout_layer(x)

        features = x

        # Logits
        logits = self.fc2(x)

        if return_features:
            return features, logits
        else:
            return logits
    

import torch.nn.functional as F

class GatedFusion_Classifier(nn.Module):
    def __init__(self, acoustic_dim, semantic_dim, num_classes=7, hidden_dim=128, dropout=0.2):
        super().__init__()
        self.acoustic_dim = acoustic_dim
        self.semantic_dim = semantic_dim
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        self.dropout = dropout

        self.ln0_1 = nn.LayerNorm(acoustic_dim)
        self.ln0_2 = nn.LayerNorm(semantic_dim)
        
        self.proj1 = nn.Linear(acoustic_dim, hidden_dim)
        self.proj2 = nn.Linear(semantic_dim, hidden_dim)

        self.gate_network = nn.Sequential(
            nn.Linear(acoustic_dim + semantic_dim, hidden_dim),
            nn.Sigmoid()
        )

        # --- 3. 分类头 ---
        self.dropout_layer = nn.Dropout(dropout)
        self.fc_hidden = nn.Linear(hidden_dim, hidden_dim)
        self.ln_hidden = nn.LayerNorm(hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, num_classes)

    def forward(self, x1, x2, return_features=False):

        if x1.dim() == 3:
            x1 = torch.mean(x1, dim=1)  # [B, D1]
        if x2.dim() == 3:
            x2 = torch.mean(x2, dim=1)  # [B, D2]

        x1_norm = self.ln0_1(x1)
        x2_norm = self.ln0_2(x2)
        
        gate_input = torch.cat([x1_norm, x2_norm], dim=1)
        g = self.gate_network(gate_input)  # [B, hidden_dim]

        x1_proj = self.proj1(x1_norm)      # [B, hidden_dim]
        x2_proj = self.proj2(x2_norm)      # [B, hidden_dim]
        fused_features = g * x1_proj + (1 - g) * x2_proj  # [B, hidden_dim]

        x = self.dropout_layer(fused_features)
        x = F.relu(self.ln_hidden(self.fc_hidden(x)))
        x = self.dropout_layer(x)

        logits = self.fc_out(x)

        if return_features:
            return fused_features, logits
        else:
            return logits


class BalancedConcatClassifier(nn.Module):
    def __init__(self, acoustic_dim, semantic_dim, num_classes=7, 
                 proj_acoustic_dim=128, proj_semantic_dim=512, 
                 hidden_dim=256, dropout=0.3):
        super().__init__()
        
        self.proj_acoustic = nn.Linear(acoustic_dim, proj_acoustic_dim)
        self.proj_semantic = nn.Linear(semantic_dim, proj_semantic_dim)
        
        concat_dim = proj_acoustic_dim + proj_semantic_dim
        
        self.ln0 = nn.LayerNorm(concat_dim)
        self.fc1 = nn.Linear(concat_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_classes)
        self.dropout_layer = nn.Dropout(dropout)

    def forward(self, x_acoustic, x_semantic, return_features=False):
        x1_proj = F.relu(self.proj_acoustic(x_acoustic)) # -> [B, proj_acoustic_dim]
        x2_proj = F.relu(self.proj_semantic(x_semantic)) # -> [B, proj_semantic_dim]
        
        fused_features = torch.cat([x1_proj, x2_proj], dim=1) # -> [B, proj_acoustic_dim + proj_semantic_dim]

        x = self.ln0(fused_features)
        x = self.dropout_layer(x)
        
        x = F.relu(self.ln1(self.fc1(x)))
        features = x
        x = self.dropout_layer(x)
        
        logits = self.fc2(x)

        if return_features:
            return features, logits
        else:
            return logits


if __name__ == "__main__":
    import inspect

    acoustic_dim = 64      # e.g., MingTok / acoustic encoder output dim
    semantic_dim = 1280    # e.g., Whisper / semantic encoder output dim
    num_classes = 7
    hidden_dim = 128
    dropout = 0.2

    models = {
        # "LinearClassifier": LinearClassifier(
        #     input_dim=semantic_dim, hidden_dim=512, num_classes=num_classes, dropout=0.4
        # ),
        "GatedFusion_Classifier": GatedFusion_Classifier(
            acoustic_dim=acoustic_dim, semantic_dim=semantic_dim,
            num_classes=num_classes, hidden_dim=512, dropout=0.4
        ),
        "BalancedConcatClassifier": BalancedConcatClassifier(
            acoustic_dim=acoustic_dim, semantic_dim=semantic_dim,
            proj_acoustic_dim=512, proj_semantic_dim=512,
            hidden_dim=512, dropout=0.4, num_classes=num_classes
        )
    }

    def count_parameters(model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("=" * 60)
    print(f"{'Model Name':<35} {'#Param (M)':>12}")
    print("-" * 60)
    for name, model in models.items():
        total_params = count_parameters(model)
        total_params_m = total_params / 1e6
        print(f"{name:<35} {total_params_m:>10.2f}M")
    print("=" * 60)