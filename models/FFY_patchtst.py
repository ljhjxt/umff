import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self, attention, d_model, d_ff=None, pred_len=None, dropout=0.1, activation="relu"):
        super(Model, self).__init__()
        d_ff = d_ff or 4 * pred_len
        self.attention = attention
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu
        self.curiosity_linear = nn.Linear(pred_len, d_model)
                                                

    def forward(self, feature, attn_mask=None, tau=None, delta=None):
        q = feature
        k_v = feature

        new_feature, _ = self.attention(
            q, k_v, k_v,
            attn_mask=attn_mask,
            tau=tau, delta=delta
        )   # [32, 7, dff]

        feature = feature + self.dropout(new_feature)   # [32, 7, d_model]

        y = feature = self.norm1(feature)   # [32, 7, d_model]
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))   # [32, 7, d_model]
        y = self.dropout(self.conv2(y).transpose(-1, 1))   # [32, 7, d_model]

        return self.norm2(y+feature)  # [32, 7, forecast_len] [32, 7, forecast_len] [32, 7, forecast_len
