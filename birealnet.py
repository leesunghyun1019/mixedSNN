import torch
import torch.nn as nn
import torch.nn.functional as F
from modules import Binarize

__all__ = ['birealnet18_search', 'birealnet18_fixed']


def conv1x1(in_planes, out_planes, stride=1):
    """1x1 convolution"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


class BinaryActivation(nn.Module):
    def __init__(self):
        super(BinaryActivation, self).__init__()

    def forward(self, x):
        out_forward = torch.sign(x)
        out_e_total = 0
        mask1 = x < -1
        mask2 = x < 0
        mask3 = x < 1
        out1 = (-1) * mask1.type(torch.float32) + (x*x + 2*x) * (1-mask1.type(torch.float32))
        out2 = out1 * mask2.type(torch.float32) + (-x*x + 2*x) * (1-mask2.type(torch.float32))
        out3 = out2 * mask3.type(torch.float32) + 1 * (1- mask3.type(torch.float32))
        out = out_forward.detach() - out3.detach() + out3
        return out


class LearnableBias(nn.Module):
    def __init__(self, out_chn):
        super(LearnableBias, self).__init__()
        self.bias = nn.Parameter(torch.zeros(1, out_chn, 1, 1), requires_grad=True)

    def forward(self, x):
        out = x + self.bias.expand_as(x)
        return out


# ============================================================
# MixedBinaryConv: DNAS search-time conv with multiple tau candidates
# ============================================================
class MixedBinaryConv(nn.Module):
    """
    Weight-level mixing of multiple Binarize modules with different tau values.
    Uses conv linearity: conv(x, sum(p_j * w_j)) = sum(p_j * conv(x, w_j))
    so only ONE conv2d is needed per forward pass.
    """
    def __init__(self, in_chn, out_chn, tau_candidates, kernel_size=3, stride=1, padding=1):
        super(MixedBinaryConv, self).__init__()
        self.stride = stride
        self.padding = padding
        self.tau_candidates = tau_candidates
        self.shape = (out_chn, in_chn, kernel_size, kernel_size)

        # Shared full-precision weight
        self.weight = nn.Parameter(torch.rand(self.shape) * 0.001, requires_grad=True)

        # Per-tau Binarize modules
        self.binarizers = nn.ModuleList([Binarize(bit_num=tau) for tau in tau_candidates])

        # Architecture parameter (logits for softmax)
        self.alpha = nn.Parameter(torch.zeros(len(tau_candidates)))

        # Gumbel-Softmax state (set by BiRealNetSearch.set_temperature)
        self.temperature = 1.0
        self.use_gumbel = False
        self.hard = False

    def forward(self, x):
        real_weights = self.weight
        scaling_factor = torch.mean(torch.mean(torch.mean(
            abs(real_weights), dim=3, keepdim=True), dim=2, keepdim=True), dim=1, keepdim=True)
        scaling_factor = scaling_factor.detach()

        if self.use_gumbel and self.training:
            probs = F.gumbel_softmax(self.alpha, tau=self.temperature, hard=self.hard, dim=0)
        else:
            probs = F.softmax(self.alpha / self.temperature, dim=0)

        # Weight-level mixing: single conv with mixed binary weights
        mixed_binary = torch.zeros_like(real_weights)
        for j, binarizer in enumerate(self.binarizers):
            mixed_binary = mixed_binary + probs[j] * binarizer(real_weights)

        y = F.conv2d(x, scaling_factor * mixed_binary, stride=self.stride, padding=self.padding)
        return y


# ============================================================
# HardBinaryConv: fixed tau (for retrain phase)
# ============================================================
class HardBinaryConv(nn.Module):
    def __init__(self, in_chn, out_chn, bit_num, kernel_size=3, stride=1, padding=1):
        super(HardBinaryConv, self).__init__()
        self.stride = stride
        self.padding = padding
        self.shape = (out_chn, in_chn, kernel_size, kernel_size)
        self.weight = nn.Parameter(torch.rand(self.shape) * 0.001, requires_grad=True)
        self.binarize = Binarize(bit_num=bit_num)

    def forward(self, x):
        real_weights = self.weight
        scaling_factor = torch.mean(torch.mean(torch.mean(
            abs(real_weights), dim=3, keepdim=True), dim=2, keepdim=True), dim=1, keepdim=True)
        scaling_factor = scaling_factor.detach()
        binary_weights = scaling_factor * self.binarize(real_weights)
        y = F.conv2d(x, binary_weights, stride=self.stride, padding=self.padding)
        return y


# ============================================================
# BasicBlock variants for search and retrain
# ============================================================
class BasicBlockSearch(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, tau_candidates, stride=1, downsample=None):
        super(BasicBlockSearch, self).__init__()
        self.move0 = LearnableBias(inplanes)
        self.binary_activation = BinaryActivation()
        self.binary_conv = MixedBinaryConv(inplanes, planes, tau_candidates, stride=stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.move1 = LearnableBias(planes)
        self.prelu = nn.PReLU(planes)
        self.move2 = LearnableBias(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x
        out = self.move0(x)
        out = self.binary_activation(out)
        out = self.binary_conv(out)
        out = self.bn1(out)
        if self.downsample is not None:
            residual = self.downsample(x)
        out += residual
        out = self.move1(out)
        out = self.prelu(out)
        out = self.move2(out)
        return out


class BasicBlockFixed(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, bit_num, stride=1, downsample=None):
        super(BasicBlockFixed, self).__init__()
        self.move0 = LearnableBias(inplanes)
        self.binary_activation = BinaryActivation()
        self.binary_conv = HardBinaryConv(inplanes, planes, bit_num, stride=stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.move1 = LearnableBias(planes)
        self.prelu = nn.PReLU(planes)
        self.move2 = LearnableBias(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x
        out = self.move0(x)
        out = self.binary_activation(out)
        out = self.binary_conv(out)
        out = self.bn1(out)
        if self.downsample is not None:
            residual = self.downsample(x)
        out += residual
        out = self.move1(out)
        out = self.prelu(out)
        out = self.move2(out)
        return out


# ============================================================
# SuperNet (search phase)
# ============================================================
class BiRealNetSearch(nn.Module):
    def __init__(self, block, layers, tau_candidates, num_classes=1000, dataset='imagenet'):
        super(BiRealNetSearch, self).__init__()
        self.inplanes = 64
        self.tau_candidates = tau_candidates

        if dataset == 'imagenet':
            self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
            self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        elif dataset == 'tinyimagenet':
            self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
            self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        else:  # cifar10
            self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
            self.maxpool = nn.Identity()

        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.AvgPool2d(kernel_size=2, stride=stride),
                conv1x1(self.inplanes, planes * block.expansion),
                nn.BatchNorm2d(planes * block.expansion),
            )
        layers = []
        layers.append(block(self.inplanes, planes, self.tau_candidates, stride, downsample))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, self.tau_candidates))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

    def arch_params(self):
        """Return architecture parameters (alpha) only."""
        params = []
        for m in self.modules():
            if isinstance(m, MixedBinaryConv):
                params.append(m.alpha)
        return params

    def model_params(self):
        """Return all parameters except architecture parameters."""
        arch_param_ids = set(id(p) for p in self.arch_params())
        return [p for p in self.parameters() if id(p) not in arch_param_ids]

    def set_temperature(self, temperature, use_gumbel=False, hard=False):
        """Set Gumbel-Softmax temperature for all MixedBinaryConv modules."""
        for m in self.modules():
            if isinstance(m, MixedBinaryConv):
                m.temperature = temperature
                m.use_gumbel = use_gumbel
                m.hard = hard

    def get_arch_probs(self):
        """Return [num_layers, num_candidates] plain softmax probs (no temperature, no Gumbel noise)."""
        probs = []
        for m in self.modules():
            if isinstance(m, MixedBinaryConv):
                probs.append(F.softmax(m.alpha, dim=0))
        return torch.stack(probs, dim=0)  # [16, num_candidates]

    def get_raw_alphas(self):
        """Return [num_layers, num_candidates] raw alpha logits."""
        alphas = []
        for m in self.modules():
            if isinstance(m, MixedBinaryConv):
                alphas.append(m.alpha.detach())
        return torch.stack(alphas, dim=0)  # [16, num_candidates]

    def derive_tau_list(self):
        """Return list of selected tau per layer (argmax of alpha)."""
        tau_list = []
        for m in self.modules():
            if isinstance(m, MixedBinaryConv):
                idx = m.alpha.argmax().item()
                tau_list.append(m.tau_candidates[idx])
        return tau_list


# ============================================================
# Fixed-tau BiRealNet (retrain phase) with per-layer tau
# ============================================================
class BiRealNetFixed(nn.Module):
    def __init__(self, block, layers, tau_list, num_classes=1000, dataset='imagenet'):
        super(BiRealNetFixed, self).__init__()
        self.inplanes = 64
        self.tau_list = tau_list
        self._layer_idx = 0  # counter for assigning per-layer tau

        if dataset == 'imagenet':
            self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
            self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        elif dataset == 'tinyimagenet':
            self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
            self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        else:  # cifar10
            self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
            self.maxpool = nn.Identity()

        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.AvgPool2d(kernel_size=2, stride=stride),
                conv1x1(self.inplanes, planes * block.expansion),
                nn.BatchNorm2d(planes * block.expansion),
            )
        layers = []
        tau = self.tau_list[self._layer_idx]
        self._layer_idx += 1
        layers.append(block(self.inplanes, planes, tau, stride, downsample))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            tau = self.tau_list[self._layer_idx]
            self._layer_idx += 1
            layers.append(block(self.inplanes, planes, tau))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


# ============================================================
# Factory functions
# ============================================================
def birealnet18_search(tau_candidates, num_classes=1000, dataset='imagenet'):
    """SuperNet for DNAS search phase."""
    return BiRealNetSearch(BasicBlockSearch, [4, 4, 4, 4], tau_candidates,
                           num_classes=num_classes, dataset=dataset)


def birealnet18_fixed(tau_list, num_classes=1000, dataset='imagenet'):
    """Fixed-tau model for retrain phase."""
    return BiRealNetFixed(BasicBlockFixed, [4, 4, 4, 4], tau_list,
                          num_classes=num_classes, dataset=dataset)
