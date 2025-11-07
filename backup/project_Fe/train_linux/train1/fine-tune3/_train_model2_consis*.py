# -*- coding: utf-8 -*-
"""
Created on Tue Aug  2 01:06:00 2022

@author: 93969
"""
# from tensorboardX import SummaryWriter
import os
import argparse
# os.chdir(r'/home/karen/xiaoyinzheng/XANES_SR/project_Co/train_linux/train4/fine-tune/')
# option needs to be changed !!!
import copy
import numpy as np
from PIL import Image

import torch
from torch import nn
import torch.optim as optim
import torch.backends.cudnn as cudnn
from torch.utils.data.dataloader import DataLoader
from tqdm import tqdm

from basicsr.models.archs.NAFNet_SR_arch import NAFNet
from datasets_consis import TrainDataset, EvalDataset
from utils import AverageMeter, calc_psnr, denormalize, tensor2numpy, PSNR, psnr_loss
import matplotlib.pyplot as plt
from option_train import args
from torch.optim.lr_scheduler import CosineAnnealingLR
from skimage import io

# from predict_from_png.py import tensor2numpy

def tensor2numpy(inputs):
    
    inputs = inputs.squeeze(0).cpu().numpy()
    inputs = inputs[0, ...]
    
    return inputs

def test():
    # test 1
    inputs = inputs[0, :, ...]
    labels = labels[0, ...]
    
    inputs = inputs.squeeze()
    labels = labels.squeeze()
    for i in inputs:
        plt.figure()
        plt.imshow(i)
    
    plt.figure()
    plt.imshow(labels)
    
    # test 2
    enhanced_images_ = enhanced_images.cpu().detach().numpy()
    inputs_ = enhanced_images_.copy()
    labels_ = labels.cpu().detach().numpy()
    inputs_ = inputs_[0, :, ...]
    labels_ = labels_[0, ...]
    
    inputs_ = inputs_.squeeze()
    labels_ = labels_.squeeze()
    for i in inputs_:
        plt.figure()
        plt.imshow(i)
    
    plt.figure()
    plt.imshow(labels_)

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--train-file', type=str, default=r'train_consis_ft3_consis2_1000.h5')
    parser.add_argument('--eval-file', type=str, default=r'eval_consis_ft3.h5')
    parser.add_argument('--outputs-dir-root', type=str, default=r'result')
    # parser.add_argument('--weights-file', type=str, default=r'D:/Research_data/RCAN_HXN/RCAN_official/Natural_2_8_pystack_align_submean/outputs_scale_2_8_submean_vgg_8_mse_pystackalign_l1/x4/x4/best.pth')
    # parser.add_argument('--weights-file', type=str, default=r'E:/Research_Data/XANES_XRFdataset_with_realdata/checkpoint_epoch_77.pth')
    # parser.add_argument('--weights-file', type=str, default=r'D:/Research_data/RCAN_HXN/Natural_images_norm_scale2_8/outputs_scale_2/x4/x4/best.pth')
    parser.add_argument('--patch_size', type=int, default=64)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--num_epochs', type=int, default=300) 
    parser.add_argument('--lr', type=float, default=1e-4)
    # parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--scale', type=int, default='4',
                help='super resolution scale')
    # parser.add_argument('--checkpoint_file', type=str, default='/home/karen/xiaoyinzheng/XANES_SR/project_Co/train_linux/train4/train/result/x1/best.pth')
    parser.add_argument('--checkpoint_file', type=str, default=None)

    args = parser.parse_args()

    args.outputs_dir = os.path.join(args.outputs_dir_root, 'x{}'.format(args.scale))
    

    if not os.path.exists(args.outputs_dir):
        os.makedirs(args.outputs_dir)
        # print(os.path.join(args.outputs_dir, 'preds'))
        os.makedirs(os.path.join(args.outputs_dir_root, 'preds'))



    cudnn.benchmark = True
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(device)
    enc_blks = [1, 1, 1, 28]
    middle_blk_num = 1
    dec_blks = [1, 1, 1, 1]
    img_channel = 1
    width = 32
    model = NAFNet(up_scale=args.scale, img_channel=img_channel, width=width, middle_blk_num=middle_blk_num,

                      enc_blk_nums=enc_blks, dec_blk_nums=dec_blks).to(device)
    

    
    # if torch.cuda.device_count() > 1:
    #     print(f"Using {torch.cuda.device_count()} GPUs!")
    #     model = nn.DataParallel(model)
    # model = RCAN(args).to(device)
    # model.to(device)
    # num_degradations = 4

    

    


    # criterion1 = nn.MSELoss()
    criterion2 = nn.L1Loss()
    l1_loss = nn.L1Loss()

    # criterion = psnr_loss
    
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.num_epochs, eta_min=0)


    train_dataset = TrainDataset(args.train_file, patch_size=args.patch_size, scale=args.scale, transform=None)
    # dataset_visualization(train_dataset, 250)
    train_dataloader = DataLoader(dataset=train_dataset,
                                  batch_size=args.batch_size,
                                  shuffle=True,
                                  num_workers=args.num_workers,
                                  pin_memory=True)
    eval_dataset = EvalDataset(args.eval_file, transform=None)
    eval_dataloader = DataLoader(dataset=eval_dataset, batch_size=1)

    best_weights = copy.deepcopy(model.state_dict())
    best_epoch = 0
    best_psnr = 0.0
    
    log_loss = []
    log_psnr = []

    print(args.outputs_dir)
    print(args.train_file)
    print(args.eval_file)
    
    start_epoch = 0
    # args.checkpoint_file = r'/home/karen/xiaoyinzheng/XANES_SR/project_Co/train_linux/train4/train/result/x1/best.pth'
    if args.checkpoint_file is not None:
        # checkpoint = torch.load(args.checkpoint_file, map_location=device)
        # model.load_state_dict(checkpoint['model_state_dict'])
        # optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        # scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        # # start_epoch = checkpoint['epoch'] + 1
        # best_psnr = checkpoint['best_psnr']
        # best_epoch = checkpoint['best_epoch']
        model.load_state_dict(torch.load(args.checkpoint_file))

    for param_group in optimizer.param_groups:
        param_group['lr'] = args.lr
        
    for epoch in range(start_epoch, args.num_epochs):

        if epoch >= 30:
            for param_group in optimizer.param_groups:
                param_group['lr'] = args.lr * 0.5
        if epoch > 150:
            for param_group in optimizer.param_groups:
                param_group['lr'] = args.lr  * 0.5 * 0.5
        if epoch > 200:
            for param_group in optimizer.param_groups:
                param_group['lr'] = args.lr  * 0.5 * 0.5 * 0.5
        if epoch > 250:
            for param_group in optimizer.param_groups:
                param_group['lr'] = args.lr  * 0.5 * 0.5 * 0.5
        # if epoch > 175:
        #     for param_group in optimizer.param_groups:
        #         param_group['lr'] = args.lr * 0.5 * 0.5 * 0.5
        # if epoch >= 5:
        #     for param_group in optimizer.param_groups:
        #         param_group['lr'] = args.lr * 0.1
        # if epoch > 25:
        #     for param_group in optimizer.param_groups:
        #         param_group['lr'] = args.lr  * 0.1 * 0.5
        # if epoch > 50:
        #     for param_group in optimizer.param_groups:
        #         param_group['lr'] = args.lr  * 0.5 * 0.5
        # # if epoch > 175:
        # #     for param_group in optimizer.param_groups:
        # #         param_group['lr'] = args.lr * 0.5 * 0.5 * 0.5

            

        model.train()
        epoch_losses = AverageMeter()

        with tqdm(total=(len(train_dataset) - len(train_dataset) % args.batch_size), ncols=80) as t:
            t.set_description('epoch: {}/{}  lr: {}'.format(epoch, args.num_epochs - 1, optimizer.param_groups[0]['lr']))

            for data in train_dataloader:
                inputs, labels = data
                # break

                inputs = inputs.to(device)
                labels = labels.to(device)
                
                
                enhanced_images = []
                for i in range(inputs.size(1)):
                    enhanced_image = model(inputs[:, i, :, :, :])
                    enhanced_images.append(enhanced_image)
                    
                    
                enhanced_images = torch.stack(enhanced_images, dim=1)
        
                # Calculate the L1 loss between each pair of enhanced images
                consistency_loss = 0.0
                num_degradations = inputs.size(1)
                for i in range(num_degradations):
                    for j in range(i + 1, num_degradations):
                        consistency_loss += l1_loss(enhanced_images[:, i, :, :, :], enhanced_images[:, j, :, :, :])
        
                # Average the consistency loss over the number of pairs
                num_pairs = num_degradations * (num_degradations - 1) / 2
                consistency_loss /= num_pairs
        
                # Calculate the L1 loss between the enhanced images and the high-resolution labels
                reconstruction_loss = 0.0
                for i in range(num_degradations):
                    reconstruction_loss += l1_loss(enhanced_images[:, i, :, :, :], labels)
        
                # Average the reconstruction loss over the number of degradations
                reconstruction_loss /= num_degradations
        
                # Total loss
                total_loss = consistency_loss + reconstruction_loss

                

                # break
                # loss = criterion1(preds, labels) + criterion2(preds, labels)
                # loss = criterion2(preds, labels)
                epoch_losses.update(total_loss.item(), len(inputs))
                

                optimizer.zero_grad()
                total_loss.backward()
                optimizer.step()


                t.set_postfix(loss='{:.6f}'.format(epoch_losses.avg))
                t.update(len(inputs))
            log_loss.append(epoch_losses.avg)
            # writer.add_scalar('Loss/train', epoch_losses.avg, epoch)
            

            # torch.save(model.state_dict(), os.path.join(args.outputs_dir, 'epoch_{}.pth'.format(epoch)))
        # scheduler.step()
        
        # eval
        model.eval()
        epoch_psnr = AverageMeter()

        for data in eval_dataloader:
            inputs, labels = data

            inputs = inputs.to(device)
            labels = labels.to(device)

            with torch.no_grad():
                preds = model(inputs)

            # preds = convert_rgb_to_y(denormalize(preds.squeeze(0)), dim_order='chw')
            # labels = convert_rgb_to_y(denormalize(labels.squeeze(0)), dim_order='chw')

            # preds = preds[args.scale:-args.scale, args.scale:-args.scale]
            # labels = labels[args.scale:-args.scale, args.scale:-args.scale]
            preds = tensor2numpy(preds)
            
            
            inputs = tensor2numpy(inputs)
            labels = tensor2numpy(labels)
            
            # break
            
            # io.imsave(rf'{epoch}_preds.tiff', preds)
            epoch_psnr.update(PSNR(preds, labels, 1), len(inputs))

        print('eval psnr: {:.2f}'.format(epoch_psnr.avg))
        log_psnr.append(epoch_psnr.avg)
        # writer.add_scalar('PSNR/eval', epoch_psnr.avg, epoch)
        # plt.figure()
        # plt.imshow(preds)
        # plt.title(f'{epoch}')
        # plt.axis('off')
        '''
        save model
        '''
        if (epoch + 1) % 10 == 0:
            state = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_psnr': best_psnr,
                'best_epoch': best_epoch
                }
            torch.save(state, os.path.join(args.outputs_dir, f'checkpoint_epoch_{epoch}_psnr{epoch_psnr.avg}.pth'))
            # weights = model.state_dict()
            # torch.save(weights, os.path.join(args.outputs_dir, f'epoch_{epoch}_psnr{epoch_psnr.avg}.pth'))
        io.imsave(rf'result/preds/{str(epoch).zfill(2)}_preds_psnr{epoch_psnr.avg}:.2f.tiff', np.float32(preds))
        if epoch_psnr.avg > best_psnr:
            state = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_psnr': best_psnr,
                'best_epoch': best_epoch
                }
            torch.save(state, os.path.join(args.outputs_dir, f'best_checkpoint_epoch_{epoch}_psnr{epoch_psnr.avg}.pth'))
            best_epoch = epoch
            best_psnr = epoch_psnr.avg
            best_weights = copy.deepcopy(model.state_dict())

    
    # writer.close()
    
    print('best epoch: {}, psnr: {:.2f}'.format(best_epoch, best_psnr))
    torch.save(best_weights, os.path.join(args.outputs_dir, 'best.pth'))
    np.save('log_loss_model2_corr_LeakyReLU.npy', log_loss)
    np.save('log_psnr_model2__corr_LeakyReLU.npy', log_psnr)
    
    
    
    
    plt.figure()
    plt.imshow(inputs)
    plt.axis('off')
    
    plt.figure()
    plt.imshow(labels)
    plt.axis('off')

    plt.figure()
    plt.imshow(preds)
    plt.axis('off')
    plt.show()
    # log_loss = np.load(r'D:/Research_data/RCAN_HXN/RCAN_official/implementation/log_loss.npy')
    # plt.figure()
    # plt.plot(log_loss[1:])
    
    # log_psnr = np.load(r'D:/Research_data/RCAN_HXN/RCAN_official/implementation/log_psnr.npy')
    # plt.figure()
    # plt.plot(log_psnr)
    