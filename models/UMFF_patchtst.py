import torch
import torch.nn as nn
import torch.nn.functional as F
from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import PatchEmbedding
from utils.FourierLayer import series_decomp
from .FFX_patchtst import Model as MyCRB
from .FFY_patchtst import Model as MyCRB_y
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats
import numpy as np
import torch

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
    def __init__(self, configs, patch_len=16, stride=8):
        super(Model, self).__init__()
        padding = stride
        self.stride = stride
        self.patch_len = patch_len
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.y_x_scale = configs.pred_len / configs.seq_len
        self.pool_size = configs.pool_size
        self.output_attention = configs.output_attention
        self.decompsition = series_decomp(configs.moving_avg)
        # Embedding
        self.patch_embeddings = nn.Sequential()
        self.patch_embedding_mu_ins = nn.Sequential()

        self.encoder_xs = nn.Sequential()
        self.encoder_ys = nn.Sequential()
        self.down_pools = nn.Sequential()

        self.padding_patch_x_layers = nn.Sequential()
        self.padding_patch_y_layers = nn.Sequential()

        for i in range(configs.layers):
            self.padding_patch_x_layers.append(nn.ReplicationPad1d((0, padding//(configs.pool_size**i))))
            self.padding_patch_y_layers.append(nn.ReplicationPad1d((0, int(self.y_x_scale * padding//(configs.pool_size**i)))))

            self.patch_embeddings.append(PatchEmbedding(configs.d_model, patch_len//(configs.pool_size**i), stride//(configs.pool_size**i), padding//(configs.pool_size**i), configs.dropout))
            if i != 0:
                self.patch_embedding_mu_ins.append(PatchEmbedding(configs.d_model,
                                                                  int(self.y_x_scale * (patch_len//(configs.pool_size**i))),
                                                                  int(self.y_x_scale * (stride//(configs.pool_size**i))),
                                                                  int(self.y_x_scale * (padding//(configs.pool_size**i))),
                                                                  configs.dropout))

            # Encoder
            if i == configs.layers - 1:
                self.encoder_xs.append(
                    Encoder(
                        [
                            EncoderLayer(
                                AttentionLayer(
                                    FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                                  output_attention=configs.output_attention), configs.d_model, configs.n_heads),
                                configs.d_model,
                                configs.d_ff,
                                dropout=configs.dropout,
                                activation=configs.activation
                            ) for l in range(configs.e_layers)
                        ],
                        norm_layer=torch.nn.LayerNorm(configs.d_model)
                    )
                )
            else:
                # MyCRB
                self.encoder_xs.append(
                    MyCRB(
                        AttentionLayer(
                            FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                          output_attention=configs.output_attention),
                            configs.d_model, configs.n_heads),
                        configs.pool_size,
                        configs.d_model,
                        configs.d_ff,
                        configs.pred_len//(configs.pool_size**i),
                        configs.enc_in,
                        configs.e_layers,
                        configs.seq_len//(configs.pool_size**i),
                        configs.patch_len//(configs.pool_size**i),
                        padding//(configs.pool_size**i),
                        dropout=configs.dropout,
                        activation=configs.activation,
                    )
                )

            self.encoder_ys.append(
                MyCRB_y(
                    AttentionLayer(
                        FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                      output_attention=configs.output_attention),
                        configs.d_model, configs.n_heads),
                    configs.d_model,
                    configs.d_ff,
                    configs.pred_len,
                    dropout=configs.dropout,
                    activation=configs.activation,
                )
            )

            self.down_pools.append(torch.nn.AvgPool1d(configs.pool_size**i))

        # Prediction Head
        self.head_nf = configs.d_model * int((configs.seq_len - patch_len) / stride + 2)
        self.head_mu = FlattenHead(configs.enc_in, self.head_nf, configs.pred_len//(configs.pool_size**(configs.layers-1)),
                                head_dropout=configs.dropout)
        self.head_sigma = FlattenHead(configs.enc_in, self.head_nf, configs.pred_len//(configs.pool_size**(configs.layers-1)),
                                head_dropout=configs.dropout)
        self.layers = configs.layers
        self.softplus = nn.Softplus()


    def forecast(self, x_enc, x_mark_enc, batch_y):
        result_layer = [[] for _ in range(self.layers)]  # result_layer[i] = [mu_out, sigma_out]
        ground_ys = [[] for _ in range(self.layers)]  # result_layer[i] = [mu_out, sigma_out]
        for layer in range(self.layers-1, -1, -1):
            dp_x = self.down_pools[layer](x_enc.permute(0, 2, 1)).permute(0, 2, 1)
            dp_y = self.down_pools[layer](batch_y.permute(0, 2, 1)).permute(0, 2, 1)

            # Normalization from Non-stationary Transformer
            means_dp_x = dp_x.mean(1, keepdim=True).detach()
            stdev_dp_x = torch.sqrt(torch.var(dp_x, dim=1, keepdim=True, unbiased=False) + 1e-5)
            dp_x = (dp_x - means_dp_x)/stdev_dp_x

            # do patching and embedding
            dp_x = dp_x.permute(0, 2, 1)    # [bs * nvars x len]
            # enc_out_dp_x: [bs * nvars x patch_num x d_model]
            enc_out_dp_x, n_vars = self.patch_embeddings[layer](dp_x)

            # _, _, N_dp_x = dp_x.shape
            # enc_out_dp_x = self.enc_embeddings[layer](dp_x, None)

            if layer == self.layers-1:
                # enc_out_dp_x: [bs * nvars x patch_num x d_model]
                last_layer_enc_out_dp_x = enc_out_dp_x
                enc_out_dp_x, attns = self.encoder_xs[layer](enc_out_dp_x)

                # enc_out_dp_x: [bs x nvars x patch_num x d_model]
                enc_out_dp_x = torch.reshape(
                    enc_out_dp_x, (-1, n_vars, enc_out_dp_x.shape[-2], enc_out_dp_x.shape[-1]))
                # enc_out_dp_x: [bs x nvars x d_model x patch_num]
                enc_out_dp_x = enc_out_dp_x.permute(0, 1, 3, 2)
                # Decoder
                mu_out_dp_x = self.head_mu(enc_out_dp_x)  # enc_out_dp_x: [bs x nvars x target_window]
                mu_out_dp_x = mu_out_dp_x.permute(0, 2, 1)
                mu_out_dp_x = mu_out_dp_x * (stdev_dp_x[:, 0, :].unsqueeze(1).repeat(1, self.pred_len//(self.pool_size**layer), 1))
                mu_out_dp_x = mu_out_dp_x + (means_dp_x[:, 0, :].unsqueeze(1).repeat(1, self.pred_len//(self.pool_size**layer), 1))

                sigma_out_dp_x = self.head_sigma(enc_out_dp_x)  # enc_out_dp_x: [bs x nvars x target_window]
                sigma_out_dp_x = sigma_out_dp_x.permute(0, 2, 1)
                sigma_out_dp_x = self.softplus(sigma_out_dp_x)
                
            else:
                mu_out, sigma_out, enc_out_dp_x = self.encoder_xs[layer](enc_out_dp_x, n_vars, last_layer_enc_out_dp_x, last_layer_enc_out_dp_y, enc_out_curiosity_y, enc_out_curiosity_x)    # [32, 7, 96] [32, 7, 96] [32, 7, 128]
                # mu_out = self.projection1(fuse_feature).permute(0, 2, 1)[:, :, :N]
                # De-Normalization from Non-stationary Transformer
                mu_out = mu_out.permute(0, 2, 1)[:, :, :n_vars]
                # print(mu_out.shape)
                mu_out = mu_out * (stdev_dp_x[:, 0, :].unsqueeze(1).repeat(1, self.pred_len//(self.pool_size**layer), 1))
                mu_out_dp_x = mu_out + (means_dp_x[:, 0, :].unsqueeze(1).repeat(1, self.pred_len//(self.pool_size**layer), 1))

                sigma_out = sigma_out.permute(0, 2, 1)
                sigma_out_dp_x = self.softplus(sigma_out)

                last_layer_enc_out_dp_x = enc_out_dp_x
            result_layer[layer] = [mu_out_dp_x, sigma_out_dp_x]
            ground_ys[layer] = dp_y

            if layer > 0:
                predict_y = mu_out_dp_x.detach()
                means_predict_y = predict_y.mean(1, keepdim=True).detach()
                stdev_predict_y = torch.sqrt(torch.var(predict_y, dim=1, keepdim=True, unbiased=False) + 1e-5)
                predict_y = (predict_y - means_predict_y)/stdev_predict_y   # [batch_size, len, n_var]
                enc_out_predict_y, n_vars = self.patch_embedding_mu_ins[layer-1](predict_y.permute(0, 2, 1))
                enc_out_predict_y = self.encoder_ys[layer-1](enc_out_predict_y, attn_mask=None)
                last_layer_enc_out_dp_y = enc_out_predict_y

                l = 1
                uncertainty = sigma_out_dp_x.detach()   #[batch_size, len, n_vars]
                uncertainty = self.padding_patch_y_layers[layer](uncertainty.permute(0, 2, 1))    # noise_x [batch_size, n_vars, len]
                uncertainty = uncertainty.unfold(dimension=-1, size=int(self.y_x_scale*(self.patch_len//(self.pool_size**layer))),
                                                 step=int(self.y_x_scale*(self.stride//(self.pool_size**layer)))    )  # noise_x [batch_size, n_var, patch_num, patch_size]
                enc_out_curiosity_y = torch.exp(-torch.square(torch.mean(uncertainty, dim=(0, 3))) / (2 * l**2))

                noise_x = self.decompsition(dp_x.permute(0, 2, 1))   # noise_x [batch_size, len, n_vars]

                noise_x = torch.abs(noise_x)
                noise_x = self.padding_patch_x_layers[layer](noise_x.permute(0, 2, 1))    # noise_x [batch_size, n_vars, len]
                noise_x = noise_x.unfold(dimension=-1, size=self.patch_len//(self.pool_size**layer), step=self.stride//(self.pool_size**layer))       # noise_x [batch_size, n_var, patch_num, patch_size]
                enc_out_curiosity_x = torch.exp(-torch.square(torch.mean(noise_x, dim=(0, 3))) / (2 * l**2))

        return result_layer, ground_ys, enc_out_dp_x[0]

    def forward(self, x_enc, x_mark_enc, batch_y):
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            result_layer, batch_y, enc_out_dp_x = self.forecast(x_enc, x_mark_enc, batch_y)
            return result_layer, batch_y, enc_out_dp_x 
        return None
