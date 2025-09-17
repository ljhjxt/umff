import torch
import torch.nn as nn
import torch.nn.functional as F
from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FlowAttention, AttentionLayer
from layers.Embed import DataEmbedding_inverted
from utils.FourierLayer import series_decomp
from .FFX_iFlowformer import Model as MyCRB
from .FFY_iFlowformer import Model as MyCRB_y


class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.pool_size = configs.pool_size
        self.output_attention = configs.output_attention
        self.decompsition = series_decomp(configs.moving_avg)
        # Embedding
        self.enc_embeddings = nn.Sequential()
        self.enc_embedding_mu_ins = nn.Sequential()

        self.encoder_xs = nn.Sequential()
        self.encoder_ys = nn.Sequential()
        self.down_pools = nn.Sequential()

        self.projection_mus = nn.Sequential()
        self.projection_sigmas = nn.Sequential()
        for i in range(configs.layers):
            self.enc_embeddings.append(DataEmbedding_inverted(configs.seq_len//(configs.pool_size**i), configs.d_model, configs.embed, configs.freq,
                                                        configs.dropout))
            if i != 0:
                self.enc_embedding_mu_ins.append(DataEmbedding_inverted(configs.pred_len//(configs.pool_size**i), configs.d_model, configs.embed, configs.freq,
                                                    configs.dropout))

            # Encoder
            if i == configs.layers - 1:
                self.encoder_xs.append(
                    Encoder(
                        [
                            EncoderLayer(
                                # AttentionLayer(
                                #     FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                #                   output_attention=configs.output_attention), configs.d_model, configs.n_heads),
                                AttentionLayer(
                                    FlowAttention(attention_dropout=configs.dropout), configs.d_model, configs.n_heads),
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
                        # AttentionLayer(
                        #     FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                        #                   output_attention=configs.output_attention),
                        #     configs.d_model, configs.n_heads),
                        AttentionLayer(
                            FlowAttention(attention_dropout=configs.dropout), configs.d_model, configs.n_heads),
                        configs.pool_size,
                        configs.d_model,
                        configs.d_ff,
                        configs.pred_len//(configs.pool_size**i),
                        configs.enc_in,
                        configs.e_layers,
                        dropout=configs.dropout,
                        activation=configs.activation,
                    )
                )

            self.encoder_ys.append(
                MyCRB_y(
                    # AttentionLayer(
                    #     FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                    #                   output_attention=configs.output_attention),
                    #     configs.d_model, configs.n_heads),
                    AttentionLayer(
                        FlowAttention(attention_dropout=configs.dropout), configs.d_model, configs.n_heads),
                    configs.d_model,
                    configs.d_ff,
                    configs.pred_len,
                    dropout=configs.dropout,
                    activation=configs.activation,
                )
            )

            self.down_pools.append(torch.nn.AvgPool1d(configs.pool_size**i))


        self.projection_mu = nn.Linear(configs.d_model, configs.pred_len//(configs.pool_size**(configs.layers-1)), bias=True)
        self.projection_sigma = nn.Linear(configs.d_model, configs.pred_len//(configs.pool_size**(configs.layers-1)), bias=True)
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

            _, _, N_dp_x = dp_x.shape
            enc_out_dp_x = self.enc_embeddings[layer](dp_x, None)

            if layer == self.layers-1:
                enc_out_dp_x, attns = self.encoder_xs[layer](enc_out_dp_x, attn_mask=None)

                mu_out_dp_x = self.projection_mu(enc_out_dp_x).permute(0, 2, 1)[:, :, :N_dp_x]
                # De-Normalization from Non-stationary Transformer
                # print(mu_out_dp_x.shape)

                mu_out_dp_x = mu_out_dp_x * (stdev_dp_x[:, 0, :].unsqueeze(1).repeat(1, self.pred_len//(self.pool_size**layer), 1))
                mu_out_dp_x = mu_out_dp_x + (means_dp_x[:, 0, :].unsqueeze(1).repeat(1, self.pred_len//(self.pool_size**layer), 1))

                sigma_out_dp_x = self.projection_sigma(enc_out_dp_x).permute(0, 2, 1)[:, :, :N_dp_x]
                sigma_out_dp_x = self.softplus(sigma_out_dp_x)
            else:
                # _, _, N = x_enc.shape
                # # Embedding
                # enc_out = self.enc_embeddings[layer](x_enc, x_mark_enc)
                mu_out, sigma_out, enc_out_dp_x = self.encoder_xs[layer](enc_out_dp_x, N_dp_x, last_layer_enc_out_dp_x, last_layer_enc_out_dp_y, enc_out_curiosity_y, enc_out_curiosity_x)    # [32, 7, 96] [32, 7, 96] [32, 7, 128]
                # mu_out = self.projection1(fuse_feature).permute(0, 2, 1)[:, :, :N]
                # De-Normalization from Non-stationary Transformer
                mu_out = mu_out.permute(0, 2, 1)[:, :, :N_dp_x]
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
                predict_y = (predict_y - means_predict_y)/stdev_predict_y
                enc_out_predict_y = self.enc_embedding_mu_ins[layer-1](predict_y, None)
                enc_out_predict_y = self.encoder_ys[layer-1](enc_out_predict_y, attn_mask=None)
                last_layer_enc_out_dp_y = enc_out_predict_y

                l = 0.75
                uncertainty = sigma_out_dp_x.detach()
                enc_out_curiosity_y = torch.exp(-torch.square(torch.mean(uncertainty, dim=(0, 1))) / (2 * l**2))

                noise_x = self.decompsition(dp_x)
                noise_x = torch.abs(noise_x)
                enc_out_curiosity_x = torch.exp(-torch.square(torch.mean(noise_x, dim=(0, 1))) / (2 * l**2))

        return result_layer, ground_ys

    def forward(self, x_enc, x_mark_enc, batch_y):
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            result_layer, batch_y = self.forecast(x_enc, x_mark_enc, batch_y)
            return result_layer, batch_y  # [[[32, 96, 7], [32, 96, 7]], [[], []], [[], []], [[], []]]
        return None
