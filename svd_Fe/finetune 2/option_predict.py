# -*- coding: utf-8 -*-
"""
Created on Thu Mar  2 01:36:27 2023

@author: 93969
"""

import argparse
# import template

parser = argparse.ArgumentParser()

# parser.add_argument('--weights-file', type=str, default=r'D:/Research_data/RCAN_HXN/Natural_images_norm_scale2_8/outputs_scale_2/x4/x4/best.pth')
parser.add_argument('--lr', type=float, default=1e-4)
# parser.add_argument('--threads', type=int, default=8)
parser.add_argument('--seed', type=int, default=123)
parser.add_argument('--num-workers', type=int, default=0)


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

# Prediction
# parser.add_argument('--weights-file', type=str, default=r'D:/Research_data/RCAN_parallel_addition/30nm_7dot5nm_step4/fine-tune/outputs_Zn_e50_1e-5/x4/x4/best.pth')
# parser.add_argument('--weights-file', type=str, default=r'D:/Research_data/RCAN_parallel_addition/30nm_7dot5nm_step4/fine-tune/outputs_Mn_e50_1e-5/x4/x4/best.pth')
# parser.add_argument('--weights-file', type=str, default=r'E:/Research_Data/XANES_XRFdataset/x4/checkpoint_epoch_11.pth')
# parser.add_argument('--image-test-file', type=str, default=r'E:/Research_Data/XANES_ptycho2/Fe_2DXANES_Model_66_median.tiff')
parser.add_argument('--sub-mean', type=bool, default=False)

# parser.add_argument('--use_fast_loader', action='store_true')
args = parser.parse_args()