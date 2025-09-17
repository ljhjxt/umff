import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self, attention, pool_size, d_model, d_ff=None, pred_len=None, enc_in=None, e_layers=None, dropout=0.1, activation="relu"):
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

        self.mu_linear1 = nn.Linear(pred_len, pred_len)
        self.mu_linear2 = nn.Linear(2*d_model, pred_len)
        # self.mu_linear2 = nn.Linear(d_model, pred_len)

        self.sigma_linear1 = nn.Linear(pred_len, pred_len)
        self.sigma_linear2 = nn.Linear(2*d_model, pred_len)
        # self.sigma_linear2 = nn.Linear(d_model, pred_len)

        self.linear_forecast1 = nn.Linear(d_ff*2, d_model)

        # self.learnable_matrix1 = nn.Parameter(torch.zeros(enc_in, d_model))
        # self.learnable_matrix2 = nn.Parameter(torch.zeros(enc_in, d_model))
        self.learnable_matrix1 = nn.Parameter(torch.empty(0))  # 占位符
        self.learnable_matrix2 = nn.Parameter(torch.empty(0))  # 占位符
        # self.learnable_matrix2 = nn.Parameter(torch.ones(enc_in, d_model))
        self.enc_in = enc_in
        self.d_model = d_model

    def forward(self, fuse_feature, N, enc_out_seasonal_x, enc_out_seasonal_y, uncertainty_y, uncertainty_x, attn_mask=None, tau=None, delta=None):
        if self.learnable_matrix1.numel() == 0:
            self.learnable_matrix1.data = uncertainty_x.unsqueeze(1).expand(-1, self.d_model).clone().to(fuse_feature.device)
        if self.learnable_matrix2.numel() == 0:
            self.learnable_matrix2.data = uncertainty_y.unsqueeze(1).expand(-1, self.d_model).clone().to(fuse_feature.device)

        # mu_in, sigma_in = result_layer
        # mu_in, sigma_in = mu_in.detach(), sigma_in.detach()
        # sigma_in = sigma_in.permute(0, 2, 1).detach()   # [32, 7, 96]
        # upsample = nn.Upsample(scale_factor=self.pool_size, mode='nearest')
        # sigma_in = upsample(sigma_in)
        # _, N, _ = sigma_in.shape

        fuse_feature = fuse_feature[:, :N, :]   # [32, 7, dff]
        # fuse_feature = torch.cat((fuse_feature, enc_out_seasonal_x/(1+mean_curiosity)), dim=-1)
        # print(self.learnable_matrix.shape)
        fuse_feature = torch.cat((fuse_feature, enc_out_seasonal_x*self.learnable_matrix1.repeat(fuse_feature.shape[0], 1, 1)), dim=-1)
        # fuse_feature = torch.cat((fuse_feature, enc_out_seasonal_x * uncertainty_y), dim=-1)
        # fuse_feature = torch.cat((fuse_feature, enc_out_seasonal_x), dim=-1)
        # fuse_feature = torch.cat((fuse_feature, enc_out_seasonal_x*self.learnable_matrix), dim=-1)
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
        y = torch.cat((y, enc_out_seasonal_y*self.learnable_matrix2.repeat(fuse_feature.shape[0], 1, 1)), dim=-1)
        # y = torch.cat((y, enc_out_seasonal_y*self.learnable_matrix2), dim=-1)
        # y = torch.cat((y, enc_out_seasonal_y * uncertainty_y), dim=-1)
        # y = torch.cat((y, enc_out_seasonal_y), dim=-1)


        mu_out = self.mu_linear2(y)   # [32, 7, forecast_len]
        # attention_adjustment = 1 / (1 + curiosity)
        # mu_out = attention_adjustment*mu_in + self.dropout(mu_out)   # [32, 7, forecast_len]
        # mu_out = mu_in + self.dropout(mu_out)   # [32, 7, forecast_len]
        # mu_out = self.dropout(mu_out)   # [32, 7, forecast_len]
        # mu_out = attention_adjustment*mu_in + (1-attention_adjustment)*self.dropout(mu_out)   # [32, 7, forecast_len]

        sigma_out = self.sigma_linear2(y)   # [32, 7, forecast_len]
        # sigma_out = sigma_in + self.dropout(sigma_out)   # [32, 7, forecast_len]

        return mu_out, sigma_out, fuse_feature   # [32, 7, forecast_len] [32, 7, forecast_len] [32, 7, forecast_len
        # return mu_out, sigma_in, fuse_feature   # [32, 7, forecast_len] [32, 7, forecast_len] [32, 7, forecast_len
