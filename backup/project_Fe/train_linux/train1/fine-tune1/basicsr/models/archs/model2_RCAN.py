# -*- coding: utf-8 -*-
"""
Created on Thu Mar  2 01:33:47 2023

@author: 93969
"""

import common

import torch.nn as nn
import torch
import argparse

def make_model(args, parent=False):
    return RCAN(args)

## Channel Attention (CA) Layer
class CALayer(nn.Module):
    def __init__(self, channel, reduction=16):
        super(CALayer, self).__init__()
        # global average pooling: feature --> point
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        # feature channel downscale and upscale --> channel weight
        self.conv_du = nn.Sequential(
                nn.Conv2d(channel, channel // reduction, 1, padding=0, bias=True),
                nn.ReLU(inplace=True),
                nn.Conv2d(channel // reduction, channel, 1, padding=0, bias=True),
                nn.Sigmoid()
        )

    def forward(self, x):
        y = self.avg_pool(x)
        y = self.conv_du(y)
        return x * y

## Residual Channel Attention Block (RCAB)
class RCAB(nn.Module):
    def __init__(
        self, conv, n_feat=64, kernel_size=3, reduction=16,
        bias=True, bn=False, act=nn.ReLU(True), res_scale=1):

        super(RCAB, self).__init__()
        modules_body = []
        for i in range(2):
            modules_body.append(conv(n_feat, n_feat, kernel_size, bias=bias))
            if bn: modules_body.append(nn.BatchNorm2d(n_feat))
            if i == 0: modules_body.append(act)
        modules_body.append(CALayer(n_feat, reduction))
        self.body = nn.Sequential(*modules_body)
        self.res_scale = res_scale

    def forward(self, x):
        res = self.body(x)
        #res = self.body(x).mul(self.res_scale)
        res += x
        return res

## Residual Group (RG)
class ResidualGroup(nn.Module):
    def __init__(self, conv, n_feat, kernel_size, reduction, act, res_scale, n_resblocks):
        super(ResidualGroup, self).__init__()
        modules_body = []
        modules_body = [
            RCAB(
                conv, n_feat, kernel_size, reduction, bias=True, bn=False, act=nn.ReLU(True), res_scale=1) \
            for _ in range(n_resblocks)]
        modules_body.append(conv(n_feat, n_feat, kernel_size))
        self.body = nn.Sequential(*modules_body)

    def forward(self, x):
        res = self.body(x)
        res += x
        return res

## Residual Channel Attention Network (RCAN)
class RCAN(nn.Module):
    def __init__(self, args, conv=common.default_conv):
        super(RCAN, self).__init__()
        
        n_resgroups = args.n_resgroups
        n_resblocks = args.n_resblocks
        n_feats = args.n_feats
        kernel_size = 3
        reduction = args.reduction 
        scale = args.scale
        act = nn.ReLU(True)
        n_colors = args.n_colors
        # act = nn.LeakyReLU(0.1, inplace=True)
        
        
        self.n_feats = n_feats
        self.kernel_size = kernel_size
        self.conv = conv(n_feats, n_feats, kernel_size)
        
        # RGB mean for DIV2K
        rgb_mean = (0.4488, 0.4371, 0.4040)
        rgb_std = (1.0, 1.0, 1.0)
        self.sub_mean = common.MeanShift(args.rgb_range, rgb_mean, rgb_std)
        
        # define head module
        modules_head = [conv(args.n_colors, n_feats, kernel_size)]
        
        # 
        modules2 = [MSRB(n_feats) for _ in range(10)]

        # define body module
        modules_body = [
            ResidualGroup(
                conv, n_feats, kernel_size, reduction, act=act, res_scale=args.res_scale, n_resblocks=n_resblocks) \
            for _ in range(n_resgroups)]

        # modules_body.append(conv(n_feats, n_feats, kernel_size))

        # define tail module
        modules_tail = [
            common.Upsampler(conv, scale, n_feats, act=False),
            conv(n_feats, n_feats, kernel_size),
            act,
            conv(n_feats, n_colors, kernel_size)]

        self.add_mean = common.MeanShift(args.rgb_range, rgb_mean, rgb_std, 1)

        self.head = nn.Sequential(*modules_head)
        # self.head2 = MSRB(n_feats)
        self.body_msrn = nn.Sequential(*modules2)
        self.body_rcan = nn.Sequential(*modules_body)
        
        self.tail = nn.Sequential(*modules_tail)

    def forward(self, x):
        # x = self.sub_mean(x)
        x = self.head(x)
        res1 = x
        x_msrn = self.body_msrn(x)
        # x = self.head2(x)
        res2 = x_msrn

        x_rcan = self.body_rcan(x)
        res3 = x_rcan
        
        # x_concat = torch.concat([res1, res2, res3], 1)
        x_concat = res1 + res2 + res3
        # print(x_concat.size())
        x = self.conv(x_concat)

        x = self.tail(x)
        # x = self.add_mean(x)

        return x 

    def load_state_dict(self, state_dict, strict=False):
        own_state = self.state_dict()
        for name, param in state_dict.items():
            if name in own_state:
                if isinstance(param, nn.Parameter):
                    param = param.data
                try:
                    own_state[name].copy_(param)
                except Exception:
                    if name.find('tail') >= 0:
                        print('Replace pre-trained upsampler to new one...')
                    else:
                        raise RuntimeError('While copying the parameter named {}, '
                                           'whose dimensions in the model are {} and '
                                           'whose dimensions in the checkpoint are {}.'
                                           .format(name, own_state[name].size(), param.size()))
            elif strict:
                if name.find('tail') == -1:
                    raise KeyError('unexpected key "{}" in state_dict'
                                   .format(name))

        if strict:
            missing = set(own_state.keys()) - set(state_dict.keys())
            if len(missing) > 0:
                raise KeyError('missing keys in state_dict: "{}"'.format(missing))
                

class MSRB(nn.Module):
    def __init__(self, n_feats, conv=common.default_conv):
        super(MSRB, self).__init__()
        self.conv3_1 = conv(n_feats, n_feats, 3)
        self.conv5_1 = conv(n_feats, n_feats, 5)
        self.conv3_2 = conv(n_feats*2, n_feats*2, 3)
        self.conv5_2 = conv(n_feats*2, n_feats*2, 5)
        self.confusion = conv(n_feats*4, n_feats, 1)
        self.relu = nn.ReLU(inplace=True)
        
        
    def forward(self, x):
        x0 = x
        x3 = self.relu(self.conv3_1(x))
        x5 = self.relu(self.conv5_1(x))
        
        x = torch.concat([x3, x5], 1)
        x3 = self.relu(self.conv3_2(x))
        x5 = self.relu(self.conv5_2(x))
        
        x = torch.concat([x3, x5], 1)
        x = self.confusion(x)
        x += x0
        
        return x
        
            
if __name__=='__main__':
    from skimage import io
    import numpy as np
    # from option import args
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    device = torch.device('cpu')
    
    # net = MSRB(64).to(device)
    
    # x = torch.rand((16, 64, 256, 256)).to(device)
    # output = net(x)
    
    # RCAN test
    # model parameters
    parser = argparse.ArgumentParser()
    parser.add_argument('--n_resgroups', type=int, default=10,
                    help='number of residual groups')
    parser.add_argument('--rgb_range', type=int, default=255,
                    help='maximum value of RGB')
    parser.add_argument('--reduction', type=int, default=16,
                    help='number of feature maps reduction')
    parser.add_argument('--scale', type=int, default='1',
                    help='super resolution scale')
    parser.add_argument('--n_resblocks', type=int, default=10,
                        help='number of residual blocks')
    parser.add_argument('--n_colors', type=int, default=1,
                            help='number of channel')
    parser.add_argument('--n_feats', type=int, default=64,
                        help='number of feature maps')
    parser.add_argument('--res_scale', type=float, default=1,
                        help='residual scaling')

    # parser.add_argument('--use_fast_loader', action='store_true')
    
    args = parser.parse_args()
    model = RCAN(args).to(device)
    x = torch.rand((2, 1, 776, 776)).to(device)
    output = model(x)
    print(output.size())
    # for child in model.children():
    #     print(child)
        
    # for name, module in model.named_modules():
    #     if isinstance(module, nn.Module):
    #         print(name)
    # img = io.imread('D:/Research_data/RCAN_HXN/RCAN_official/eval/3787.png')
    # width, height = np.int32(img.shape[1]/4), np.int32(img.shape[0]/4)
    # lr = cv2.resize(img, (width, height), interpolation=cv2.INTER_CUBIC)
    # # lr = lr / 255
    # # lr = np.expand_dims(lr, 2)

    # lr = np.expand_dims(np.array(lr).astype(np.float32).transpose([2, 0, 1]), 0)
    # # hr = np.expand_dims(np.array(hr).astype(np.float32).transpose([2, 0, 1]), 0)
    # lr = torch.from_numpy(lr).to(device)
    
    # net = RCAN(args).to(device)
    # net.train()
    # preds = net(lr)