"""
DNAS Phase 2: Retrain with fixed per-layer tau derived from search.
Loads tau_list from search checkpoint (or manual --tau-list), then trains
a standard BiRealNet with per-layer HardBinaryConv from scratch.
lamba cost : 0.1 alpha cost:1
4.76Mbit
CUDA_VISIBLE_DEVICES=0,1 python train_retrain.py --dataset cifar10 --data /workspace/datasets/CIFAR10 --batch_size 256 --epochs 100 --tau-list 7 6 7 5 6 6 4 5 3 3 5 3 5 5 4 2
"""
import os
import sys
import shutil
import numpy as np
import time
import torch
import random
import logging
import argparse
import torch.nn as nn
import torch.utils
import torch.backends.cudnn as cudnn
from torchvision import datasets, transforms
import torchvision.models as models

from utils import (DistributionLoss, CrossEntropyLabelSmooth, Lighting,
                   AverageMeter, ProgressMeter, save_checkpoint, accuracy)
from birealnet import birealnet18_fixed

parser = argparse.ArgumentParser("DNAS SNN Retrain")
parser.add_argument('--batch_size', type=int, default=256)
parser.add_argument('--epochs', type=int, default=200)
parser.add_argument('--learning_rate', type=float, default=1e-3)
parser.add_argument('--weight_decay', type=float, default=0)
parser.add_argument('--save', type=str, default='./models')
parser.add_argument('--data', metavar='DIR', help='path to dataset')
parser.add_argument('--label_smooth', type=float, default=0.1)
parser.add_argument('--teacher', type=str, default='resnet34')
parser.add_argument('-j', '--workers', default=4, type=int)
parser.add_argument('--dataset', type=str, default='cifar10',
                    choices=['imagenet', 'cifar10', 'tinyimagenet'])

# tau source
parser.add_argument('--search-checkpoint', type=str, default='models/search_checkpoint.pth.tar',
                    help='path to search phase checkpoint (extracts tau_list)')
parser.add_argument('--tau-list', type=int, nargs='+', default=None,
                    help='manual per-layer tau list (16 values)')
parser.add_argument('--seed', type=int, default=0, help='random seed for reproducibility')

args = parser.parse_args()

CLASSES = 10 if args.dataset == 'cifar10' else (200 if args.dataset == 'tinyimagenet' else 1000)

if not os.path.exists('log'):
    os.mkdir('log')

log_format = '%(asctime)s %(message)s'
logging.basicConfig(stream=sys.stdout, level=logging.INFO,
                    format=log_format, datefmt='%m/%d %I:%M:%S %p')
fh = logging.FileHandler('log/retrain_log.txt')
fh.setFormatter(logging.Formatter(log_format))
logging.getLogger().addHandler(fh)


def _prepare_tinyimagenet_val(root):
    val_dir = os.path.join(root, 'val')
    organized = os.path.join(root, 'val_organized')
    if os.path.isdir(organized):
        return organized
    ann_file = os.path.join(val_dir, 'val_annotations.txt')
    img_dir = os.path.join(val_dir, 'images')
    os.makedirs(organized, exist_ok=True)
    with open(ann_file) as f:
        for line in f:
            fname, cls = line.strip().split('\t')[:2]
            cls_dir = os.path.join(organized, cls)
            os.makedirs(cls_dir, exist_ok=True)
            src = os.path.join(img_dir, fname)
            dst = os.path.join(cls_dir, fname)
            if not os.path.exists(dst):
                shutil.copy2(src, dst)
    logging.info(f'Tiny ImageNet val organized -> {organized}')
    return organized


def get_tau_list():
    """Extract tau_list from search checkpoint or CLI args."""
    if args.tau_list is not None:
        assert len(args.tau_list) == 16, f"tau-list must have 16 values, got {len(args.tau_list)}"
        return args.tau_list

    if args.search_checkpoint is not None:
        ckpt = torch.load(args.search_checkpoint, map_location='cpu')
        tau_list = ckpt['tau_list_derived']
        logging.info(f"Loaded tau_list from {args.search_checkpoint}: {tau_list}")
        return tau_list

    raise ValueError("Must provide either --search-checkpoint or --tau-list")


def main():
    if not torch.cuda.is_available():
        sys.exit(1)

    start_t = time.time()
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    cudnn.benchmark = True
    cudnn.enabled = True
    logging.info("args = %s", args)

    tau_list = get_tau_list()
    logging.info(f"Retrain tau_list: {tau_list}")

    # ---- Model ----
    model_student = birealnet18_fixed(tau_list=tau_list, num_classes=CLASSES,
                                       dataset=args.dataset)
    logging.info('student:')
    logging.info(model_student)
    model_student = nn.DataParallel(model_student).cuda()

    # ---- Teacher ----
    if args.dataset == 'imagenet':
        model_teacher = models.__dict__[args.teacher](pretrained=True)
        model_teacher = nn.DataParallel(model_teacher).cuda()
        for p in model_teacher.parameters():
            p.requires_grad = False
        model_teacher.eval()
        criterion_train = DistributionLoss()
    else:
        model_teacher = None
        criterion_train = CrossEntropyLabelSmooth(CLASSES, args.label_smooth).cuda()

    criterion = nn.CrossEntropyLoss().cuda()

    # ---- Optimizer ----
    all_parameters = model_student.parameters()
    weight_parameters = []
    for pname, p in model_student.named_parameters():
        if p.ndimension() == 4 or 'conv' in pname:
            weight_parameters.append(p)
    weight_parameters_id = list(map(id, weight_parameters))
    other_parameters = list(filter(lambda p: id(p) not in weight_parameters_id,
                                   model_student.parameters()))

    optimizer = torch.optim.Adam(
        [{'params': other_parameters},
         {'params': weight_parameters, 'weight_decay': args.weight_decay}],
        lr=args.learning_rate)

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: (1.0 - step / args.epochs), last_epoch=-1)

    start_epoch = 0
    best_top1_acc = 0

    # ---- Load step1 checkpoint for ImageNet ----
    if args.dataset == 'imagenet':
        ba_ckpt = os.path.join(args.save, 'checkpoint_ba.pth.tar')
        if os.path.exists(ba_ckpt):
            checkpoint = torch.load(ba_ckpt)
            model_student.load_state_dict(checkpoint['state_dict'], strict=False)
            logging.info(f"Loaded step1 checkpoint: {ba_ckpt}")

    # ---- Resume ----
    checkpoint_tar = os.path.join(args.save, 'retrain_checkpoint.pth.tar')
    if os.path.exists(checkpoint_tar):
        logging.info('loading checkpoint {} ..........'.format(checkpoint_tar))
        checkpoint = torch.load(checkpoint_tar)
        start_epoch = checkpoint['epoch']
        best_top1_acc = checkpoint['best_top1_acc']
        model_student.load_state_dict(checkpoint['state_dict'], strict=False)
        logging.info("loaded checkpoint {} epoch = {}".format(checkpoint_tar, checkpoint['epoch']))

    for epoch in range(start_epoch):
        scheduler.step()

    # ---- Data ----
    train_loader, val_loader = build_data_loaders()

    # ---- Train ----
    for epoch in range(start_epoch, args.epochs):
        train_loss, train_top1, train_top5 = train(
            epoch, train_loader, model_student, model_teacher,
            criterion_train, optimizer, scheduler)
        val_loss, val_top1, val_top5 = validate(
            epoch, val_loader, model_student, criterion)

        is_best = False
        if val_top1 > best_top1_acc:
            best_top1_acc = val_top1
            is_best = True

        save_retrain_checkpoint({
            'epoch': epoch + 1,
            'state_dict': model_student.state_dict(),
            'best_top1_acc': best_top1_acc,
            'optimizer': optimizer.state_dict(),
            'tau_list': tau_list,
        }, is_best, args.save)

        logging.info(f"Epoch {epoch}: train_top1={train_top1:.2f}, "
                     f"val_top1={val_top1:.2f}, best={best_top1_acc:.2f}")

    logging.info(f"Retrain complete. Best val acc: {best_top1_acc:.2f}")
    logging.info(f"tau_list: {tau_list}")
    logging.info(f"Total time: {(time.time() - start_t)/3600:.2f} hours")


def train(epoch, train_loader, model_student, model_teacher,
          criterion, optimizer, scheduler):
    batch_time = AverageMeter('Time', ':6.3f')
    data_time = AverageMeter('Data', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')
    top1 = AverageMeter('Acc@1', ':6.2f')
    top5 = AverageMeter('Acc@5', ':6.2f')
    progress = ProgressMeter(
        len(train_loader),
        [batch_time, data_time, losses, top1, top5],
        prefix="Epoch: [{}]".format(epoch))

    model_student.train()
    if model_teacher is not None:
        model_teacher.eval()
    end = time.time()
    scheduler.step()

    for param_group in optimizer.param_groups:
        cur_lr = param_group['lr']
    logging.info(f'learning_rate: {cur_lr}')

    for i, (images, target) in enumerate(train_loader):
        data_time.update(time.time() - end)
        images = images.cuda()
        target = target.cuda()

        logits_student = model_student(images)
        if model_teacher is not None:
            logits_teacher = model_teacher(images)
            loss = criterion(logits_student, logits_teacher)
        else:
            loss = criterion(logits_student, target)

        prec1, prec5 = accuracy(logits_student, target, topk=(1, 5))
        n = images.size(0)
        losses.update(loss.item(), n)
        top1.update(prec1.item(), n)
        top5.update(prec5.item(), n)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        batch_time.update(time.time() - end)
        end = time.time()

        if i % 50 == 0:
            progress.display(i)

    return losses.avg, top1.avg, top5.avg


def validate(epoch, val_loader, model, criterion):
    batch_time = AverageMeter('Time', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')
    top1 = AverageMeter('Acc@1', ':6.2f')
    top5 = AverageMeter('Acc@5', ':6.2f')
    progress = ProgressMeter(
        len(val_loader), [batch_time, losses, top1, top5], prefix='Test: ')

    model.eval()
    with torch.no_grad():
        end = time.time()
        for i, (images, target) in enumerate(val_loader):
            images = images.cuda()
            target = target.cuda()
            logits = model(images)
            loss = criterion(logits, target)
            pred1, pred5 = accuracy(logits, target, topk=(1, 5))
            n = images.size(0)
            losses.update(loss.item(), n)
            top1.update(pred1[0], n)
            top5.update(pred5[0], n)
            batch_time.update(time.time() - end)
            end = time.time()
            if i % 50 == 0:
                progress.display(i)

        logging.info(' * acc@1 {top1.avg:.3f} acc@5 {top5.avg:.3f}'.format(
            top1=top1, top5=top5))

    return losses.avg, top1.avg, top5.avg


def build_data_loaders():
    """Build standard train/val data loaders (full datasets, no split)."""
    if args.dataset == 'tinyimagenet':
        val_organized = _prepare_tinyimagenet_val(args.data)
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])
        train_loader = torch.utils.data.DataLoader(
            datasets.ImageFolder(
                os.path.join(args.data, 'train'),
                transforms.Compose([
                    transforms.RandomResizedCrop(64),
                    transforms.RandomHorizontalFlip(),
                    transforms.ToTensor(),
                    normalize,
                ])),
            batch_size=args.batch_size, shuffle=True,
            num_workers=args.workers, pin_memory=True)
        val_loader = torch.utils.data.DataLoader(
            datasets.ImageFolder(
                val_organized,
                transforms.Compose([
                    transforms.Resize(64),
                    transforms.CenterCrop(64),
                    transforms.ToTensor(),
                    normalize,
                ])),
            batch_size=args.batch_size, shuffle=False,
            num_workers=args.workers, pin_memory=True)
        return train_loader, val_loader

    elif args.dataset == 'cifar10':
        normalize = transforms.Normalize(mean=[0.4914, 0.4822, 0.4465],
                                         std=[0.2023, 0.1994, 0.2010])
        train_loader = torch.utils.data.DataLoader(
            datasets.CIFAR10(
                root=args.data, train=True, download=True,
                transform=transforms.Compose([
                    transforms.RandomCrop(32, padding=4),
                    transforms.RandomHorizontalFlip(),
                    transforms.ToTensor(),
                    normalize,
                ])),
            batch_size=args.batch_size, shuffle=True,
            num_workers=args.workers, pin_memory=True)
        val_loader = torch.utils.data.DataLoader(
            datasets.CIFAR10(
                root=args.data, train=False, download=True,
                transform=transforms.Compose([transforms.ToTensor(), normalize])),
            batch_size=args.batch_size, shuffle=False,
            num_workers=args.workers, pin_memory=True)
        return train_loader, val_loader

    else:  # imagenet
        traindir = os.path.join(args.data, 'train')
        valdir = os.path.join(args.data, 'val')
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])
        train_loader = torch.utils.data.DataLoader(
            datasets.ImageFolder(traindir, transforms.Compose([
                transforms.RandomResizedCrop(224, scale=(0.08, 1.0)),
                Lighting(0.1),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                normalize,
            ])),
            batch_size=args.batch_size, shuffle=True,
            num_workers=args.workers, pin_memory=True)
        val_loader = torch.utils.data.DataLoader(
            datasets.ImageFolder(valdir, transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                normalize,
            ])),
            batch_size=args.batch_size, shuffle=False,
            num_workers=args.workers, pin_memory=True)
        return train_loader, val_loader


def save_retrain_checkpoint(state, is_best, save_dir):
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    filename = os.path.join(save_dir, 'retrain_checkpoint.pth.tar')
    torch.save(state, filename)
    if is_best:
        best_filename = os.path.join(save_dir, 'retrain_best.pth.tar')
        shutil.copyfile(filename, best_filename)


if __name__ == '__main__':
    main()
