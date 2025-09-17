import torch
import torch.nn as nn
import math
from einops import rearrange, reduce, repeat


class moving_avg(nn.Module):
    """
    Moving average block to highlight the trend of time series
    """

    def __init__(self, kernel_size, stride):
        super(moving_avg, self).__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
        # padding on the both ends of time series
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1))
        x = x.permute(0, 2, 1)
        return x


class FourierLayer(nn.Module):
    """
    Model seasonality of time series using the inverse DFT.
    Modified for input shape: [batchsize, n_variable, seq_len]
    """
    def __init__(self, factor=1, low_freq=1):
        super().__init__()
        self.factor = factor  # 控制提取的频率数量
        self.low_freq = low_freq  # 忽略的最低频率

    def forward(self, x):
        # x: [batchsize, n_variable, seq_len]
        batchsize, n_variable, seq_len = x.shape

        # Perform Fourier Transform along the time dimension
        fft_x = torch.fft.fft(x, dim=2)  # FFT on the time dimension

        # Mask out low frequencies (e.g., DC component)
        fft_x[:, :, :self.low_freq] = 0  # Remove the lowest `self.low_freq` frequencies
        fft_x[:, :, -self.low_freq:] = 0  # Also handle negative frequencies (Hermitian symmetry)

        # Optionally limit the number of frequencies to extract
        max_freq = int(seq_len * self.factor)
        if max_freq < seq_len // 2:  # Ensure we do not truncate too much
            fft_x[:, :, max_freq:-max_freq] = 0

        # Perform Inverse Fourier Transform and return real part
        return torch.fft.ifft(fft_x, dim=2).real

class series_decomp(nn.Module):
    """
    Series decomposition block
    """

    def __init__(self, kernel_size):
        super(series_decomp, self).__init__()
        self.trend = moving_avg(kernel_size, stride=1)
        self.seasonal = FourierLayer()

    def forward(self, x):
        # x_enc: [batch_size, his_len, n_vars]
        trend = self.trend(x)
        x = x - trend
        # print("x-trend: ", x)
        seasonal = self.seasonal(x.permute(0, 2, 1)).permute(0, 2, 1)
        # print("seasonal: ", seasonal)
        # exit()
        noise = x - seasonal
        # noise = x - trend

        # return (x ** 2) / (noise ** 2 + 1e-8)
        return noise


import torch
import numpy as np
import matplotlib.pyplot as plt

# 定义测试序列
def generate_time_series(seq_len=100, n_vars=1, batch_size=1, normalize=True, standardize=False):
    """
    生成一个带趋势、季节性和噪声的时间序列，并进行归一化或标准化
    """
    t = np.arange(seq_len)
    trend = 0.05 * t  # 趋势部分
    seasonality = 2 * np.sin(2 * np.pi * t / 20)  # 季节性部分 (周期为20)
    noise = 0.5 * np.random.randn(seq_len)  # 噪声部分

    # 合成时间序列
    series = trend + seasonality + noise

    # 归一化或标准化
    if normalize:
        min_val = series.min()
        max_val = series.max()
        series = (series - min_val) / (max_val - min_val)  # [0, 1] 归一化
    elif standardize:
        mean = series.mean()
        std = series.std()
        series = (series - mean) / std  # 零均值单位方差标准化

    # 转换为所需形状 [batch_size, seq_len, n_vars]
    series = series.reshape(batch_size, seq_len, n_vars)

    return series, trend, seasonality, noise

# # 初始化模型
# kernel_size = 5
# x_enc = generate_time_series(seq_len=100, n_vars=1, batch_size=1)[0]
# x_enc = torch.tensor(x_enc, dtype=torch.float32)
#
# # 加载 series_decomp 模块
# model = series_decomp(kernel_size=kernel_size)
#
# # 分解时间序列
# with torch.no_grad():
#     noise = model(x_enc)
#     trend = model.trend(x_enc)
#     seasonal = model.seasonal((x_enc - trend).permute(0, 2, 1)).permute(0, 2, 1)
#
# # 提取分解结果
# original_series = x_enc.numpy().squeeze()  # 原始序列
# trend = trend.numpy().squeeze()  # 趋势
# seasonal = seasonal.numpy().squeeze()  # 季节性
# noise = noise.numpy().squeeze()  # 噪声
#
# # 可视化结果
# plt.figure(figsize=(12, 8))
#
# plt.subplot(4, 1, 1)
# plt.plot(original_series, label="Original Series")
# plt.legend()
#
# plt.subplot(4, 1, 2)
# plt.plot(trend, label="Trend")
# plt.legend()
#
# plt.subplot(4, 1, 3)
# plt.plot(seasonal, label="Seasonality")
# plt.legend()
#
# plt.subplot(4, 1, 4)
# plt.plot(noise, label="Noise")
# plt.legend()
#
# plt.tight_layout()
# plt.show()

# class FourierLayer(nn.Module):
#     """
#     Model seasonality of time series using the inverse DFT.
#     Modified for input shape: [batchsize, n_variable, seq_len]
#     """
#     def __init__(self, factor=1, low_freq=1):
#         super().__init__()
#         self.factor = factor  # 控制提取的频率数量
#         self.low_freq = low_freq  # 忽略的最低频率
#
#     def forward(self, x):
#         # 对去趋势后的数据进行傅里叶变换，提取周期性成分
#         fft_x = torch.fft.fft(x, dim=2)  # 对时间维度进行傅里叶变换
#         fft_x[:, 0, :] = 0  # 去掉直流分量（即均值部分）
#         return torch.fft.ifft(fft_x, dim=2).real
#
#         # """x: (batchsize, n_variable, seq_len)"""
#         # b, n, t = x.shape  # 输入的形状
#         # x_freq = torch.fft.rfft(x, dim=2)  # 对 seq_len 维度进行快速傅里叶变换
#         #
#         # # 截取需要的频率部分
#         # if t % 2 == 0:
#         #     x_freq = x_freq[:, :, self.low_freq:-1]
#         #     f = torch.fft.rfftfreq(t)[self.low_freq:-1]
#         # else:
#         #     x_freq = x_freq[:, :, self.low_freq:]
#         #     f = torch.fft.rfftfreq(t)[self.low_freq:]
#         #
#         # # 按振幅选取 Top-k 重要频率
#         # x_freq, index_tuple = self.topk_freq(x_freq)
#         #
#         # # 将频率张量扩展到与 x_freq 对应的形状
#         # f = repeat(f, 'f -> b n f', b=x_freq.size(0), n=x_freq.size(1)).to(x_freq.device)
#         # f = rearrange(f[index_tuple], 'b n f -> b n f ()').to(x_freq.device)
#         #
#         # # 重建时间序列
#         # return self.extrapolate(x_freq, f, t)
#
#     def extrapolate(self, x_freq, f, t):
#         """
#         使用逆傅里叶变换重建时间序列
#         """
#         # 合并正频率和负频率
#         x_freq = torch.cat([x_freq, x_freq.conj()], dim=2)
#         f = torch.cat([f, -f], dim=2)
#
#         # 创建时间索引
#         t = rearrange(torch.arange(t, dtype=torch.float), 't -> () () () t').to(x_freq.device)
#
#         # 提取振幅和相位
#         amp = rearrange(x_freq.abs(), 'b n f -> b n f ()')
#         phase = rearrange(x_freq.angle(), 'b n f -> b n f ()')
#
#         # 使用公式进行时间序列重建
#         x_time = amp * torch.cos(2 * math.pi * f * t + phase)
#         return reduce(x_time, 'b n f t -> b n t', 'sum')
#
#     def topk_freq(self, x_freq):
#         """
#         按振幅选取 Top-k 重要频率
#         """
#         length = x_freq.shape[2]  # 获取频率维度的长度
#         top_k = int(self.factor * math.log(length))  # 计算 Top-k 的数量
#
#         # 对频谱振幅进行排序，选取最大的 Top-k 频率
#         values, indices = torch.topk(x_freq.abs(), top_k, dim=2, largest=True, sorted=True)
#         print(values)
#
#         # 构造索引元组
#         mesh_a, mesh_b = torch.meshgrid(torch.arange(x_freq.size(0)), torch.arange(x_freq.size(1)), indexing='ij')
#         index_tuple = (mesh_a.unsqueeze(2), mesh_b.unsqueeze(2), indices)
#         x_freq = x_freq[index_tuple]
#         return x_freq, index_tuple