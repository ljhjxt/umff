import torch
import torch.nn as nn


class GaussianNLLLoss(nn.Module):
    def __init__(self):
        super(GaussianNLLLoss, self).__init__()
        self.mseLoss = nn.MSELoss()
        self.maeLoss = nn.L1Loss()


    def forward(self, mu, sigma, target, layer, lambda1):

        # mse_loss = self.mseLoss(mu, target)
        mae_loss = self.maeLoss(mu, target)
        # 计算NLL损失
        nll_loss = 0.5 * torch.log(2 * torch.pi * sigma ** 2) + (target - mu) ** 2 / (2 * sigma ** 2)
        # nll_loss = 0.5 * sigma ** 2 + (target - mu) ** 2 / (2 * sigma ** 2)
        # nll_loss = (target - mu) ** 2

        # 将批量的损失值求平均
        # return torch.mean(nll_loss)
        # if lossName == "first layer":
        #     return 0.5 * (0.9 * mae_loss + 0.1 * torch.mean(nll_loss))
        return (lambda1 * mae_loss + (1-lambda1) * torch.mean(nll_loss)) / (2**layer)
        # return 0.5 * mae_loss + 0.5 * torch.mean(nll_loss)
        # return mae_loss
        # sigma = 0
        # return torch.mean((1 / (1+sigma)) * (target - mu) ** 2)
        # return mse_loss


class SigmaSmallerLoss(nn.Module):
    def __init__(self):
        super(SigmaSmallerLoss, self).__init__()

    def forward(self, sigma_out):

        loss = 1 / (torch.mean(sigma_out[0] - sigma_out[1]))

        # 将批量的损失值求平均
        return loss