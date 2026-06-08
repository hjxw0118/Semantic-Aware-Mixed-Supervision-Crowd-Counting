import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from skimage.transform import resize
from tqdm import tqdm
import pandas as pd

""" This implementation is based on: https://github.com/joeyee/Onet"""

class SCFusion(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, cnt_feature , seg_feature):

        seg_feature_negative = self.generate_negative(seg_feature)
        jsd_loss = self.compute_loss(cnt_feature, seg_feature, seg_feature_negative)
        return jsd_loss

    def generate_negative(self,seg_feature):
        """output_seg =====> ([16, 2, 64, 64])"""
        seg_feature_marg = seg_feature[torch.randperm(seg_feature.shape[0])]
        return seg_feature_marg

    def jensen_shannon_divergence(self, Li, Si, Sprime):
        '''
        self inner product of L and S for the same samples, to compute the left part of JSD eq.
        Sprime is computed by the adversarial input.
        :param L: local feature of the encoder part in Unet
        :param S: class probability of the original input
        :param Sprime: class probability of the adversarial input
        :return: JSD value of two probability distributions. jsd(L,S)
        '''
        assert (Li.dim() == 4 and Si.dim() == 4 and Sprime.dim() == 4)
        LS = torch.einsum("bpxy,bpxy->bxy", Li, Si) 
        LSp = torch.einsum("bpxy,bpxy->bxy", Li, Sprime)
        jsd = -1 * self.log1pexp(-1 * LS).mean() - self.log1pexp(LSp).mean()
        assert (torch.isnan(jsd) == False)
        return jsd

    def log1pexp(self, x):
        '''
        compute numerically stable log(1+exp(x))
        based on the paper:
        https://cran.r-project.org/web/packages/Rmpfr/vignettes/log1mexp-note.pdf
        :param x:
        :return:
        '''
        x[x <= -37.] = torch.exp(x[x <= -37.])
        idx = (x > -37) * (x <= 18.)
        x[idx] = torch.log(1 + torch.exp(x[idx]))
        idx = (x > 18.) * (x < 33.3)
        x[idx] = x[idx] + torch.exp(-x[idx])
        # x[x>33.3] remain unchanged
        return x

    def compute_loss(self, Lt, St, Sd):

        jsd = getattr(self, "jensen_shannon_divergence", None) 
        if callable(jsd):
            jsd_value = jsd(Lt, St, Sd)
            jsd_loss = -jsd_value
            return jsd_loss


