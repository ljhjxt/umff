import torch
import torch.nn as nn
import torch.nn.functional as F

class FlattenHead(nn.Module):
    def __init__(self, n_vars, nf, target_window, head_dropout=0):
        super().__init__()
        self.n_vars = n_vars
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):  # x: [bs x nvars x d_model x patch_num]
        x = self.flatten(x)
        x = self.linear(x)
        x = self.dropout(x)
        return x

class Model(nn.Module):
    def __init__(self, attention, pool_size, d_model, d_ff=None, pred_len=None, enc_in=None, e_layers=None, seq_len=None, patch_len=None, stride=None, dropout=0.1, activation="relu"):
        super(Model, self).__init__()
        # self.e_layers = 1
        self.pool_size = pool_size
        d_ff = d_ff or 4 * pred_len
        self.attention = attention
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        # self.attentions = nn.ModuleList(attentions)
        # self.conv1s, self.conv2s, self.norm1s, self.norm2s = nn.ModuleList(), nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        # for _ in range(e_layers):
        #     self.conv1s.append(nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1))
        #     self.conv2s.append(nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1))
        #     self.norm1s.append(nn.LayerNorm(d_model))
        #     self.norm2s.append(nn.LayerNorm(d_model))
        # self.norm = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

        # self.mu_linear2 = nn.Linear(2*d_model, pred_len)
        # self.sigma_linear2 = nn.Linear(2*d_model, pred_len)
        self.linear_forecast1 = nn.Linear(d_ff*2, d_model)

        self.head_nf = 2 * d_model * int((seq_len - patch_len) / stride + 2)
        self.head_mu = FlattenHead(enc_in, self.head_nf, pred_len, head_dropout=dropout)
        self.head_sigma = FlattenHead(enc_in, self.head_nf, pred_len, head_dropout=dropout)

        self.learnable_matrix1 = nn.Parameter(torch.empty(0))  # 占位符
        self.learnable_matrix2 = nn.Parameter(torch.empty(0))  # 占位符

        self.enc_in = enc_in
        self.d_model = d_model

    def forward(self, fuse_feature, N, enc_out_seasonal_x, enc_out_seasonal_y, uncertainty_y, uncertainty_x, attn_mask=None, tau=None, delta=None):
        # if uncertainty_y.shape[1] == 13:
        #     uncertainty_y = uncertainty_y[:, :12].clone()
        if self.learnable_matrix1.numel() == 0:
            self.learnable_matrix1.data = uncertainty_x.unsqueeze(2).expand(-1, -1, self.d_model).clone().to(fuse_feature.device)   # [n_var, patch_num, d_model]
            # self.learnable_matrix1 = self.learnable_matrix1.repeat(fuse_feature.shape[0]//self.learnable_matrix1.shape[0], 1, 1) # [n_var, patch_num, d_model]
            # self.learnable_matrix1.data = self.learnable_matrix1.data.repeat(
            #     fuse_feature.shape[0] // self.learnable_matrix1.shape[0], 1, 1
            # )

        if self.learnable_matrix2.numel() == 0:
            self.learnable_matrix2.data = uncertainty_y.unsqueeze(2).expand(-1, -1, self.d_model).clone().to(fuse_feature.device)
            # self.learnable_matrix2 = self.learnable_matrix2.repeat(fuse_feature.shape[0]//self.learnable_matrix1.shape[0], 1, 1) # [n_var, patch_num, d_model]
            # self.learnable_matrix2.data = self.learnable_matrix2.data.repeat(
            #     fuse_feature.shape[0] // self.learnable_matrix2.shape[0], 1, 1
            # )

        # fuse_feature: [bs * nvars x patch_num x d_model]
        # fuse_feature = torch.cat((fuse_feature,
        #                           enc_out_seasonal_x*self.learnable_matrix1.repeat(fuse_feature.shape[0] // self.learnable_matrix1.shape[0], 1, 1)),
        #                          dim=-1)
        
        fuse_feature = torch.cat((fuse_feature,
                                  enc_out_seasonal_x*self.learnable_matrix1.repeat(fuse_feature.shape[0] // self.learnable_matrix1.shape[0], 1, 1)),
                                 dim=-1)
        # fuse_feature = torch.cat((fuse_feature, enc_out_seasonal_x * uncertainty_y), dim=-1)
        fuse_feature = self.linear_forecast1(fuse_feature)   # [32, 7, d_model]

        q = fuse_feature
        k_v = fuse_feature
        # k_v = fuse_feature * mean_curiosity
        # k_v = fuse_feature * (1-mean_curiosity)
        # k_v = fuse_feature
        # print(q.shape)
        # print(k_v.shape)

        # for index in range(self.e_layers):
        #     new_feature, _ = self.attentions[index](
        #         fuse_feature, fuse_feature, fuse_feature,
        #         attn_mask=attn_mask,
        #         tau=tau, delta=delta
        #     )  # [32, 7, dff]
        #
        #     fuse_feature = fuse_feature + self.dropout(new_feature)  # [32, 7, d_model]
        #
        #     y = fuse_feature = self.norm1s[index](fuse_feature)  # [32, 7, d_model]
        #     y = self.dropout(self.activation(self.conv1s[index](y.transpose(-1, 1))))  # [32, 7, d_model]
        #     y = self.dropout(self.conv2s[index](y).transpose(-1, 1))  # [32, 7, d_model]
        #     y = fuse_feature = self.norm2s[index](fuse_feature + y)
        # y = self.norm(y)
        new_feature, _ = self.attention(
            q, k_v, k_v,
            attn_mask=attn_mask,
            tau=tau, delta=delta
        )   # [32, 7, dff]

        fuse_feature = fuse_feature + self.dropout(new_feature)   # [32, 7, d_model]

        y = fuse_feature = self.norm1(fuse_feature)   # [32, 7, d_model]
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))   # [32, 7, d_model]
        y = self.dropout(self.conv2(y).transpose(-1, 1))   # [32, 7, d_model]
        # y = self.norm2(fuse_feature + y)
        # y = self.norm(y)
        # min_val = torch.min(uncertainty_y)
        # max_val = torch.max(uncertainty_y)
        # uncertainty_y = (uncertainty_y - min_val) / (max_val - min_val) * (1.1 - 0.9) + 0.9
        # y = torch.cat((y, enc_out_seasonal_y*self.learnable_matrix2), dim=-1)
        if enc_out_seasonal_y.shape != y.shape:
            enc_out_seasonal_y = enc_out_seasonal_y[:, :y.shape[1], :]

        y = torch.cat((y, enc_out_seasonal_y*
                       self.learnable_matrix2.repeat(fuse_feature.shape[0] // self.learnable_matrix1.shape[0], 1, 1)),
                      dim=-1)

        y = torch.reshape(
            y, (-1, N, y.shape[-2], y.shape[-1]))
        y = y.permute(0, 1, 3, 2)

        mu_out = self.head_mu(y)   # [32, 7, forecast_len]
        sigma_out = self.head_sigma(y)   # [32, 7, forecast_len]

        return mu_out, sigma_out, fuse_feature   # [32, 7, forecast_len] [32, 7, forecast_len] [32, 7, forecast_len
        # return mu_out, sigma_in, fuse_feature   # [32, 7, forecast_len] [32, 7, forecast_len] [32, 7, forecast_len
