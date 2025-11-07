# -*- coding: utf-8 -*-
"""
Created on Thu Mar  2 01:36:27 2023

@author: 93969
"""

import argparse
# import template

parser = argparse.ArgumentParser()
parser.add_argument('--train-file', type=str, default=r'E:/Research_Data/XANES_XRFdataset_with_realdata/finetune_train_MnZn_pty_N24_t7.h5')
parser.add_argument('--eval-file', type=str, default=r'E:/Research_Data/XANES_XRFdataset_with_realdata/finetune_eval_MnZn_pty_N24_t7.h5')
parser.add_argument('--outputs-dir', type=str, default=r'E:\Research_Data\XANES_XRFdataset_with_realdata\t18_MnZn_smallsmallpty_N24')
# parser.add_argument('--weights-file', type=str, default=r'D:/Research_data/RCAN_HXN/RCAN_official/Natural_2_8_pystack_align_submean/outputs_scale_2_8_submean_vgg_8_mse_pystackalign_l1/x4/x4/best.pth')
# parser.add_argument('--weights-file', type=str, default=r'E:/Research_Data/XANES_XRFdataset_with_realdata/checkpoint_epoch_77.pth')
# parser.add_argument('--weights-file', type=str, default=r'D:/Research_data/RCAN_HXN/Natural_images_norm_scale2_8/outputs_scale_2/x4/x4/best.pth')
parser.add_argument('--patch_size', type=int, default=48)
parser.add_argument('--batch_size', type=int, default=8)
parser.add_argument('--num_epochs', type=int, default=30)
parser.add_argument('--lr', type=float, default=1e-5)
# parser.add_argument('--threads', type=int, default=8)
parser.add_argument('--seed', type=int, default=123)
parser.add_argument('--num-workers', type=int, default=0)
parser.add_argument('--checkpoint_file', type=str, default=r'E:/Research_Data/XANES_XRFdataset/x4/checkpoint_epoch_77.pth')
# parser.add_argument('--checkpoint_file', type=str, default=r'E:/Research_Data/XANES_XRFdataset_with_realdata/t5_MnZn_pty_N24/x4/checkpoint_epoch_21.pth')

# parser.add_argument('--model', default='RCAN',
#                 help='model name')
# Model
parser.add_argument('--n_resgroups', type=int, default=10,
                help='number of residual groups')
parser.add_argument('--rgb_range', type=int, default=255,
                help='maximum value of RGB')
parser.add_argument('--reduction', type=int, default=16,
                help='number of feature maps reduction')
parser.add_argument('--scale', type=int, default='4',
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