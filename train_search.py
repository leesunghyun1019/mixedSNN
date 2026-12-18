"""
DNAS Phase 1: Bi-level architecture search for per-layer tau.
- Step A: update model weights w on train data
- Step B: update architecture params alpha on val data (after warmup)

CUDA_VISIBLE_DEVICES=0,1 python train_search.py --dataset cifar10 --data /workspace/datasets/CIFAR10 --batch_size 128 --epochs 50 --lambda-cost 0.1
"""
import os
import sys
import shutil
import numpy as np
import time
import math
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
from birealnet import birealnet18_search
from cost import get_layer_meta, compute_expected_cost, compute_cost_range

parser = argparse.ArgumentParser("DNAS SNN Search")
parser.add_argument('--batch_size', type=int, default=128)
parser.add_argument('--epochs', type=int, default=50)
parser.add_argument('--learning_rate', type=float, default=1e-3, help='w learning rate')
parser.add_argument('--weight_decay', type=float, default=0)
parser.add_argument('--save', type=str, default='./models')
parser.add_argument('--data', metavar='DIR', help='path to dataset')
parser.add_argument('--label_smooth', type=float, default=0.1)
parser.add_argument('--teacher', type=str, default='resnet34')
parser.add_argument('-j', '--workers', default=4, type=int)
parser.add_argument('--dataset', type=str, default='cifar10',
                    choices=['imagenet', 'cifar10', 'tinyimagenet'])

# DNAS-specific args
parser.add_argument('--tau-candidates', type=int, nargs='+', default=[1, 2, 3, 4, 5, 6, 7, 8],
                    help='tau candidate values')
parser.add_argument('--lambda-cost', type=float, default=0.1,
                    help='cost loss weight (higher = more compression)')
parser.add_argument('--alpha-cost', type=float, default=1.0,
                    help='cost split: 1.0=storage only, 0.0=bitops only (default 0.5)')
parser.add_argument('--alpha-lr', type=float, default=0.001, help='alpha learning rate')
parser.add_argument('--alpha-wd', type=float, default=0, help='alpha weight decay')
parser.add_argument('--warmup-epochs', type=int, default=10,
                    help='epochs to train w before updating alpha')

# Gumbel-Softmax args
parser.add_argument('--use-gumbel', action='store_true', default=False,
                    help='use Gumbel-Softmax instead of vanilla softmax for alpha')
parser.add_argument('--temp-init', type=float, default=5.0,
                    help='initial Gumbel-Softmax temperature (default: 5.0)')
parser.add_argument('--temp-final', type=float, default=1.0,
                    help='final Gumbel-Softmax temperature (default: 1.0)')

args = parser.parse_args()

CLASSES = 10 if args.dataset == 'cifar10' else (200 if args.dataset == 'tinyimagenet' else 1000)

if not os.path.exists('log'):
    os.mkdir('log')

log_format = '%(asctime)s %(message)s'
logging.basicConfig(stream=sys.stdout, level=logging.INFO,
                    format=log_format, datefmt='%m/%d %I:%M:%S %p')
fh = logging.FileHandler('log/search_log.txt')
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


def main():
    if not torch.cuda.is_available():
        sys.exit(1)

    start_t = time.time()
    cudnn.benchmark = True
    cudnn.enabled = True
    logging.info("args = %s", args)

    # ---- Model ----
    model = birealnet18_search(tau_candidates=args.tau_candidates,
                               num_classes=CLASSES, dataset=args.dataset)
    logging.info(model)
    model = nn.DataParallel(model).cuda()

    # ---- Teacher (ImageNet only) ----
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

    criterion_val = nn.CrossEntropyLoss().cuda()

    # ---- Optimizers ----
    # Model weights optimizer (excludes alpha)
    model_params = model.module.model_params()
    weight_parameters = []
    other_parameters = []
    for p in model_params:
        if p.ndimension() == 4:
            weight_parameters.append(p)
        else:
            other_parameters.append(p)

    optimizer_w = torch.optim.Adam(
        [{'params': other_parameters},
         {'params': weight_parameters, 'weight_decay': args.weight_decay}],
        lr=args.learning_rate)

    scheduler_w = torch.optim.lr_scheduler.LambdaLR(
        optimizer_w, lambda step: (1.0 - step / args.epochs), last_epoch=-1)

    # Architecture params optimizer
    optimizer_alpha = torch.optim.Adam(
        model.module.arch_params(),
        lr=args.alpha_lr, weight_decay=args.alpha_wd)

    # ---- Cost range (constant) ----
    layer_meta = get_layer_meta(args.dataset)
    storage_min, storage_max, bitops_min, bitops_max = compute_cost_range(layer_meta, args.tau_candidates)
    logging.info(f"Cost range: storage=[{storage_min:.0f}, {storage_max:.0f}], "
                 f"bitops=[{bitops_min:.0f}, {bitops_max:.0f}]")

    # ---- Data loaders ----
    train_loader, val_loader = build_data_loaders()

    # ---- Resume ----
    start_epoch = 0
    best_top1_acc = 0
    checkpoint_tar = os.path.join(args.save, 'search_checkpoint.pth.tar')
    if os.path.exists(checkpoint_tar):
        logging.info('loading checkpoint {} ..........'.format(checkpoint_tar))
        checkpoint = torch.load(checkpoint_tar)
        start_epoch = checkpoint['epoch']
        best_top1_acc = checkpoint['best_top1_acc']
        model.load_state_dict(checkpoint['state_dict'], strict=False)
        optimizer_w.load_state_dict(checkpoint['optimizer_w'])
        optimizer_alpha.load_state_dict(checkpoint['optimizer_alpha'])
        logging.info("loaded checkpoint {} epoch = {}".format(checkpoint_tar, checkpoint['epoch']))

    for epoch in range(start_epoch):
        scheduler_w.step()

    # ---- Load step1 checkpoint for ImageNet ----
    if args.dataset == 'imagenet' and start_epoch == 0:
        ba_ckpt = os.path.join(args.save, 'checkpoint_ba.pth.tar')
        if os.path.exists(ba_ckpt):
            checkpoint = torch.load(ba_ckpt)
            model.load_state_dict(checkpoint['state_dict'], strict=False)
            logging.info(f"Loaded step1 checkpoint: {ba_ckpt}")

    # ---- Training loop ----
    loss_acc_min, loss_acc_max = float('inf'), float('-inf')
    storage_loss_min, storage_loss_max = float('inf'), float('-inf')
    bitops_loss_min, bitops_loss_max = float('inf'), float('-inf')

    for epoch in range(start_epoch, args.epochs):
        update_alpha = (epoch >= args.warmup_epochs)

        # Temperature schedule (exponential decay, always soft)
        if args.use_gumbel:
            progress = epoch / max(args.epochs - 1, 1)
            temperature = args.temp_init * (args.temp_final / args.temp_init) ** progress
            model.module.set_temperature(temperature, use_gumbel=True, hard=False)
        else:
            temperature = 1.0
            model.module.set_temperature(1.0, use_gumbel=False, hard=False)

        train_loss, train_top1, train_top5, loss_acc_avg, storage_avg, bitops_avg = train_epoch(
            epoch, train_loader, val_loader, model, model_teacher,
            criterion_train, criterion_val, optimizer_w, optimizer_alpha,
            scheduler_w, layer_meta, storage_min, storage_max,
            bitops_min, bitops_max, update_alpha)

        val_loss, val_top1, val_top5 = validate(epoch, val_loader, model, criterion_val)

        # Track loss component ranges (only when alpha is updated)
        if update_alpha and loss_acc_avg > 0:
            loss_acc_min = min(loss_acc_min, loss_acc_avg)
            loss_acc_max = max(loss_acc_max, loss_acc_avg)
            storage_loss_min = min(storage_loss_min, storage_avg)
            storage_loss_max = max(storage_loss_max, storage_avg)
            bitops_loss_min = min(bitops_loss_min, bitops_avg)
            bitops_loss_max = max(bitops_loss_max, bitops_avg)

        # Log architecture state
        arch_probs = model.module.get_arch_probs()
        tau_list = model.module.derive_tau_list()
        exp_storage, exp_bitops = compute_expected_cost(arch_probs, layer_meta, args.tau_candidates)

        logging.info(f"Epoch {epoch}: tau_list = {tau_list}, temp={temperature:.4f}")
        logging.info(f"  arch_probs:\n{arch_probs.detach().cpu().numpy()}")
        storage_loss_val = (exp_storage.item() - storage_min) / (storage_max - storage_min)
        bitops_loss_val = (exp_bitops.item() - bitops_min) / (bitops_max - bitops_min)
        cost_loss_val = args.alpha_cost * storage_loss_val + (1 - args.alpha_cost) * bitops_loss_val
        logging.info(f"  expected_storage = {exp_storage.item():.0f} bits "
                     f"(norm={storage_loss_val:.4f})")
        logging.info(f"  expected_bitops = {exp_bitops.item():.0f} "
                     f"(norm={bitops_loss_val:.4f})")
        logging.info(f"  cost_loss = {cost_loss_val:.4f} "
                     f"(storage={storage_loss_val:.4f}, bitops={bitops_loss_val:.4f}, "
                     f"alpha_cost={args.alpha_cost})")
        logging.info(f"  train_top1 = {train_top1:.2f}, train_top5 = {train_top5:.2f}, val_top1 = {val_top1:.2f}, val_top5 = {val_top5:.2f}")
        if update_alpha and loss_acc_avg > 0:
            logging.info(f"  loss_components: loss_acc={loss_acc_avg:.4f}, "
                         f"storage_loss={storage_avg:.4f}, bitops_loss={bitops_avg:.4f}, "
                         f"lambda*cost={args.lambda_cost * (args.alpha_cost * storage_avg + (1 - args.alpha_cost) * bitops_avg):.4f}")

        if val_top1 > best_top1_acc:
            best_top1_acc = val_top1

        save_search_checkpoint({
            'epoch': epoch + 1,
            'state_dict': model.state_dict(),
            'best_top1_acc': best_top1_acc,
            'optimizer_w': optimizer_w.state_dict(),
            'optimizer_alpha': optimizer_alpha.state_dict(),
            'tau_list_derived': tau_list,
            'tau_candidates': args.tau_candidates,
            'arch_probs': arch_probs.detach().cpu(),
            'raw_alphas': model.module.get_raw_alphas().cpu(),
            'temperature': temperature,
            'use_gumbel': args.use_gumbel,
        }, args.save)

    # Final summary
    final_tau = model.module.derive_tau_list()
    logging.info(f"\n{'='*60}")
    logging.info(f"Search complete. Best val acc: {best_top1_acc:.2f}")
    logging.info(f"Final tau_list: {final_tau}")
    logging.info(f"Total time: {(time.time() - start_t)/3600:.2f} hours")
    if loss_acc_max > float('-inf'):
        logging.info(f"\n--- Loss Component Ranges (epoch avg, after warmup) ---")
        logging.info(f"  loss_acc      : {loss_acc_min:.4f} ~ {loss_acc_max:.4f}")
        logging.info(f"  storage_loss  : {storage_loss_min:.4f} ~ {storage_loss_max:.4f}")
        logging.info(f"  bitops_loss   : {bitops_loss_min:.4f} ~ {bitops_loss_max:.4f}")
        cost_min = args.alpha_cost * storage_loss_min + (1 - args.alpha_cost) * bitops_loss_min
        cost_max = args.alpha_cost * storage_loss_max + (1 - args.alpha_cost) * bitops_loss_max
        logging.info(f"  lambda*cost   : {args.lambda_cost * cost_min:.4f} ~ {args.lambda_cost * cost_max:.4f}")
        logging.info(f"  loss_acc / (lambda*cost) ratio: {loss_acc_min / (args.lambda_cost * cost_max + 1e-8):.1f} ~ {loss_acc_max / (args.lambda_cost * cost_min + 1e-8):.1f}")
    logging.info(f"{'='*60}")


def train_epoch(epoch, train_loader, val_loader, model, model_teacher,
                criterion_train, criterion_val, optimizer_w, optimizer_alpha,
                scheduler_w, layer_meta, storage_min, storage_max,
                bitops_min, bitops_max, update_alpha):
    batch_time = AverageMeter('Time', ':6.3f')
    data_time = AverageMeter('Data', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')
    top1 = AverageMeter('Acc@1', ':6.2f')
    top5 = AverageMeter('Acc@5', ':6.2f')
    alpha_acc_meter = AverageMeter('AlphaAcc', ':.4f')
    alpha_storage_meter = AverageMeter('AlphaStorage', ':.4f')
    alpha_bitops_meter = AverageMeter('AlphaBitops', ':.4f')

    progress = ProgressMeter(
        len(train_loader),
        [batch_time, data_time, losses, top1, top5],
        prefix="Epoch: [{}]".format(epoch))

    model.train()
    if model_teacher is not None:
        model_teacher.eval()

    scheduler_w.step()
    for param_group in optimizer_w.param_groups:
        cur_lr = param_group['lr']
    logging.info(f'learning_rate: {cur_lr}')

    val_iter = iter(val_loader) if update_alpha else None
    end = time.time()

    for i, (images, target) in enumerate(train_loader):
        data_time.update(time.time() - end)
        images = images.cuda()
        target = target.cuda()

        # Step A: update model weights w
        logits = model(images)
        if model_teacher is not None:
            teacher_logits = model_teacher(images)
            loss_w = criterion_train(logits, teacher_logits)
        else:
            loss_w = criterion_train(logits, target)

        optimizer_w.zero_grad()
        loss_w.backward()
        optimizer_w.step()

        # Measure accuracy
        prec1, prec5 = accuracy(logits, target, topk=(1, 5))
        n = images.size(0)
        losses.update(loss_w.item(), n)
        top1.update(prec1.item(), n)
        top5.update(prec5.item(), n)

        # Step B: update architecture params alpha (on val data)
        if update_alpha:
            try:
                val_images, val_target = next(val_iter)
            except StopIteration:
                val_iter = iter(val_loader)
                val_images, val_target = next(val_iter)

            val_images = val_images.cuda()
            val_target = val_target.cuda()

            val_logits = model(val_images)
            loss_acc = criterion_val(val_logits, val_target)

            # Cost regularization
            arch_probs = model.module.get_arch_probs()
            exp_storage, exp_bitops = compute_expected_cost(
                arch_probs, layer_meta, args.tau_candidates)
            # Normalize to 0~1 range (raw expected cost, min-max — same form for both)
            storage_loss = (exp_storage - storage_min) / (storage_max - storage_min)
            bitops_loss = (exp_bitops - bitops_min) / (bitops_max - bitops_min)
            cost_loss = args.alpha_cost * storage_loss + (1 - args.alpha_cost) * bitops_loss
            loss_alpha = loss_acc + args.lambda_cost * cost_loss

            optimizer_alpha.zero_grad()
            loss_alpha.backward()
            optimizer_alpha.step()

            alpha_acc_meter.update(loss_acc.item())
            alpha_storage_meter.update(storage_loss.item())
            alpha_bitops_meter.update(bitops_loss.item())

        batch_time.update(time.time() - end)
        end = time.time()

        if i % 50 == 0:
            progress.display(i)

    return (losses.avg, top1.avg, top5.avg,
            alpha_acc_meter.avg, alpha_storage_meter.avg, alpha_bitops_meter.avg)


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
    """Build train/val data loaders. Every dataset splits its training set 50/50."""
    if args.dataset == 'tinyimagenet':
        val_organized = _prepare_tinyimagenet_val(args.data)
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])
        full_train = datasets.ImageFolder(
            os.path.join(args.data, 'train'),
            transforms.Compose([
                transforms.RandomResizedCrop(64),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                normalize,
            ]))
        # Split train into train/val for arch search
        n_train = len(full_train) // 2
        n_val = len(full_train) - n_train
        train_set, val_set_search = torch.utils.data.random_split(
            full_train, [n_train, n_val],
            generator=torch.Generator().manual_seed(42))

        train_loader = torch.utils.data.DataLoader(
            train_set, batch_size=args.batch_size, shuffle=True,
            num_workers=args.workers, pin_memory=True)
        # Val loader for alpha update (from train split)
        val_loader_search = torch.utils.data.DataLoader(
            val_set_search, batch_size=args.batch_size, shuffle=True,
            num_workers=args.workers, pin_memory=True)

        # We use the search val split for both alpha update and validation
        # (real val set is used in retrain phase)
        return train_loader, val_loader_search

    elif args.dataset == 'cifar10':
        normalize = transforms.Normalize(mean=[0.4914, 0.4822, 0.4465],
                                         std=[0.2023, 0.1994, 0.2010])
        full_train = datasets.CIFAR10(
            root=args.data, train=True, download=True,
            transform=transforms.Compose([
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                normalize,
            ]))
        # 50/50 split for bi-level optimization
        n_train = len(full_train) // 2
        n_val = len(full_train) - n_train
        train_set, val_set = torch.utils.data.random_split(
            full_train, [n_train, n_val],
            generator=torch.Generator().manual_seed(42))

        train_loader = torch.utils.data.DataLoader(
            train_set, batch_size=args.batch_size, shuffle=True,
            num_workers=args.workers, pin_memory=True)
        val_loader = torch.utils.data.DataLoader(
            val_set, batch_size=args.batch_size, shuffle=True,
            num_workers=args.workers, pin_memory=True)
        return train_loader, val_loader

    else:  # imagenet
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])
        full_train = datasets.ImageFolder(
            os.path.join(args.data, 'train'),
            transforms.Compose([
                transforms.RandomResizedCrop(224, scale=(0.08, 1.0)),
                Lighting(0.1),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                normalize,
            ]))
        # 50/50 split for bi-level optimization; the real ImageNet val set is
        # held out for the retrain phase and never touches alpha.
        n_train = len(full_train) // 2
        n_val = len(full_train) - n_train
        train_set, val_set = torch.utils.data.random_split(
            full_train, [n_train, n_val],
            generator=torch.Generator().manual_seed(42))

        train_loader = torch.utils.data.DataLoader(
            train_set, batch_size=args.batch_size, shuffle=True,
            num_workers=args.workers, pin_memory=True)
        val_loader = torch.utils.data.DataLoader(
            val_set, batch_size=args.batch_size, shuffle=True,
            num_workers=args.workers, pin_memory=True)
        return train_loader, val_loader


def save_search_checkpoint(state, save_dir):
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    filename = os.path.join(save_dir, 'search_checkpoint.pth.tar')
    torch.save(state, filename)


if __name__ == '__main__':
    main()
