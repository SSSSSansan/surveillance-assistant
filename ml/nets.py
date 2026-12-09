"""Сети: ImageNet-бэкбон (ResNet18 / MobileNetV3-Small) или SigLIP + линейные головы. Требует torch.

Net.forward(x) -> {атрибут: логиты [B, число_классов]}. Головы: color (14), type (12), gender (3).
Режим "multi" = один Net с несколькими головами (общий энкодер); режим "separate" = по одному Net на атрибут.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ml.data import VOCAB

SIGLIP_ID = "google/siglip-base-patch16-224"  # тот же, что у M2 (vlm/describers/siglip.py)
IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
HALF = ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
ARCHS = ("resnet18", "mobilenet_v3_small", "siglip", "tiny")


def norm_stats(arch):
    return HALF if arch == "siglip" else IMAGENET


class Backbone(nn.Module):
    def __init__(self, arch, pretrained=True, siglip_id=SIGLIP_ID):
        # pretrained: True = веса ImageNet / SigLIP; "config" = та же архитектура без весов; False = без весов (siglip: крошечная, для тестов)
        super().__init__()
        self.arch = arch
        if arch == "resnet18":
            import torchvision
            m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained is True else None)
            m.fc = nn.Identity()
            self.m, self.dim = m, 512
        elif arch == "mobilenet_v3_small":
            import torchvision
            m = torchvision.models.mobilenet_v3_small(
                weights=torchvision.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained is True else None)
            m.classifier = nn.Identity()  # features -> avgpool -> flatten -> 576
            self.m, self.dim = m, 576
        elif arch == "siglip":
            from transformers import SiglipVisionConfig, SiglipVisionModel
            if pretrained is True:
                self.m = SiglipVisionModel.from_pretrained(siglip_id)
            elif pretrained == "config":  # настоящая архитектура, веса потом из чекпоинта (скачивается только config)
                try:
                    cfg = SiglipVisionConfig.from_pretrained(siglip_id)
                except Exception:  # noqa: BLE001  (нет доступа к Hugging Face)
                    import os
                    if os.environ.get("SIGLIP_OFFLINE_CONFIG") != "1":
                        raise
                    # без интернета: значения по умолчанию SiglipVisionConfig = google/siglip-base-patch16-224;
                    # форму тензоров проверяет load_state_dict, числа проверяет сверка с предсказаниями сервера
                    cfg = SiglipVisionConfig()
                self.m = SiglipVisionModel(cfg)
            else:  # для тестов без интернета: та же архитектура, случайные веса, маленькая
                self.m = SiglipVisionModel(SiglipVisionConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                                                              num_attention_heads=2, image_size=224, patch_size=32))
            self.dim = self.m.config.hidden_size
        elif arch == "tiny":  # только для смоук-теста
            self.m = nn.Sequential(nn.Conv2d(3, 16, 3, 2, 1), nn.ReLU(), nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(),
                                   nn.AdaptiveAvgPool2d(1), nn.Flatten())
            self.dim = 32
        else:
            raise ValueError(f"неизвестная архитектура {arch}; доступно {ARCHS}")

    def forward(self, x):
        if self.arch == "siglip":
            out = self.m(pixel_values=x)
            f = getattr(out, "pooler_output", None)
            return f if f is not None else out.last_hidden_state.mean(1)
        return self.m(x)

    def last_blocks(self, k):
        """Параметры последних k блоков (+ финальные нормализация и пулинг у SigLIP)."""
        if self.arch == "siglip":
            vm = getattr(self.m, "vision_model", self.m)  # transformers 4.x: .vision_model; 5.x: слои прямо в модели
            mods = list(vm.encoder.layers)[-k:] + [vm.post_layernorm]
            if getattr(vm, "head", None) is not None:
                mods.append(vm.head)
        elif self.arch == "resnet18":
            mods = [self.m.layer4]
        elif self.arch == "mobilenet_v3_small":
            mods = list(self.m.features)[-3:]
        else:
            mods = [self.m]
        return [p for mod in mods for p in mod.parameters()]


class Net(nn.Module):
    def __init__(self, arch, attrs, pretrained=True):
        super().__init__()
        self.arch, self.attrs = arch, list(attrs)
        self.backbone = Backbone(arch, pretrained)
        # префикс h_: имя "type" занято методом nn.Module.type
        self.heads = nn.ModuleDict({"h_" + a: nn.Linear(self.backbone.dim, len(VOCAB[a])) for a in self.attrs})

    def forward(self, x):
        f = self.backbone(x)
        return {a: self.heads["h_" + a](f) for a in self.attrs}


def set_trainable(net, mode, unfreeze=2):
    """mode: all | heads | last. Возвращает (параметры_головы, параметры_бэкбона_обучаемые)."""
    for p in net.parameters():
        p.requires_grad = False
    head_p = [p for p in net.heads.parameters()]
    for p in head_p:
        p.requires_grad = True
    bb = []
    if mode == "all":
        bb = list(net.backbone.parameters())
    elif mode == "last":
        bb = net.backbone.last_blocks(unfreeze)
    for p in bb:
        p.requires_grad = True
    return head_p, bb
