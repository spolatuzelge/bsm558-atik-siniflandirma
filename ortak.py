"""Tüm not defterlerinin ortak kullandığı yardımcılar.

İçerik: yollar/sabitler, işlenmiş veriyi yükleme, normalizasyon, modeller,
Grad-CAM için hedef katman ve bozulma (dayanıklılık) fonksiyonları.
"""
import os, glob, random
import numpy as np
import torch, torch.nn as nn
import torchvision.transforms.functional as TF
from PIL import Image
from torchvision import models

# ---------------------------------------------------------------- yollar/sabitler
KOK = os.path.dirname(os.path.abspath(__file__))
HAM = os.path.join(KOK, "data", "ham-data")
ISLENMIS = os.path.join(KOK, "data", "islenmis-data")
MODELLER = os.path.join(KOK, "models")
SINIFLAR = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
BOYUT = 160          # CPU'da hızlı eğitim için 224 yerine 160
SEED = 42
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)   # ImageNet istatistikleri
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def tohum(s=SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


# ---------------------------------------------------------------- veri
def islenmis_yukle(bolum):
    """data/islenmis-data/<bolum>/<sinif>/*.png -> (uint8 tensör N,3,H,W), etiketler, dosya yolları."""
    yollar, etiket = [], []
    for i, s in enumerate(SINIFLAR):
        for p in sorted(glob.glob(os.path.join(ISLENMIS, bolum, s, "*.png"))):
            yollar.append(p); etiket.append(i)
    X = np.stack([np.asarray(Image.open(p).convert("RGB")) for p in yollar])
    X = torch.from_numpy(X).permute(0, 3, 1, 2).contiguous()
    return X, torch.tensor(etiket), yollar


def normalle(x):
    """uint8 (0-255) ya da float (0-1) tensörü ImageNet ortalama/std ile normalize eder."""
    if x.dtype == torch.uint8:
        x = x.float() / 255.0
    return (x - MEAN) / STD


# ---------------------------------------------------------------- modeller
class KendiCNN(nn.Module):
    """Sıfırdan tasarlanan CNN.
    4 blok: [Conv3x3-BN-ReLU] x2 -> MaxPool -> Dropout2d; kanallar 32-64-128-256.
    Düzleştirme yerine Global Average Pooling, ardından 2 katmanlı sınıflayıcı."""
    def __init__(self, n=6):
        super().__init__()
        def blok(i, o, p):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                nn.MaxPool2d(2), nn.Dropout2d(p))
        self.ozellik = nn.Sequential(blok(3, 32, 0.05), blok(32, 64, 0.10),
                                     blok(64, 128, 0.15), blok(128, 256, 0.20))
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.sinif = nn.Sequential(nn.Flatten(), nn.Dropout(0.4), nn.Linear(256, 128),
                                   nn.ReLU(inplace=True), nn.Dropout(0.3), nn.Linear(128, n))

    def forward(self, x):
        return self.sinif(self.gap(self.ozellik(x)))


def model_kur(ad, n=6, onegitimli=True):
    """ad: 'CNN' | 'ResNet18' | 'MobileNetV3-Small' | 'EfficientNet-B0'"""
    if ad == "CNN":
        return KendiCNN(n)
    if ad == "ResNet18":
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if onegitimli else None)
        m.fc = nn.Linear(m.fc.in_features, n)
    elif ad == "MobileNetV3-Small":
        m = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT if onegitimli else None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, n)
    elif ad == "EfficientNet-B0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if onegitimli else None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, n)
    else:
        raise ValueError(ad)
    return m


def gradcam_katmani(ad, m):
    """Grad-CAM ısı haritasının alınacağı son konvolüsyonel katman."""
    if ad == "CNN": return m.ozellik[-1][5]          # son bloktaki 2. ReLU
    if ad == "ResNet18": return m.layer4[-1]
    return m.features[-1]                            # MobileNetV3 / EfficientNet


# ---------------------------------------------------------------- Grad-CAM
def gradcam(model, katman, x, sinif=None):
    """x: normalize edilmiş (1,3,H,W). Döner: (H,W) 0-1 arası ısı haritası, tahmin edilen sınıf."""
    model.eval()
    tut = {}
    h = katman.register_forward_hook(lambda m, i, o: tut.__setitem__("a", o))
    with torch.enable_grad():
        x = x.clone().requires_grad_(True)
        cikis = model(x)
        sinif = int(cikis.argmax(1)) if sinif is None else sinif
        g = torch.autograd.grad(cikis[0, sinif], tut["a"])[0]
    h.remove()
    w = g.mean(dim=(2, 3), keepdim=True)                      # kanal ağırlıkları
    cam = torch.relu((w * tut["a"]).sum(1, keepdim=True))     # ağırlıklı toplam
    cam = torch.nn.functional.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
    cam = cam[0, 0].detach()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam.numpy(), sinif


# ---------------------------------------------------------------- bozulmalar
BOZULMALAR = {                      # tür -> şiddet seviyeleri (1,2,3)
    "bulaniklik": [1.0, 2.0, 3.0],  # Gauss bulanıklığı sigma
    "gurultu":    [0.05, 0.10, 0.20],  # Gauss gürültüsü std (0-1 ölçeğinde)
    "karanlik":   [0.7, 0.5, 0.3],  # parlaklık çarpanı
}


def bozulma_uygula(x_uint8, tur, deger):
    """x_uint8 (N,3,H,W) -> bozulmuş float (0-1) tensör."""
    x = x_uint8.float() / 255.0
    if tur == "bulaniklik":
        k = int(2 * round(3 * deger) + 1)
        return TF.gaussian_blur(x, [k, k], [deger, deger])
    if tur == "gurultu":
        g = torch.Generator().manual_seed(SEED)
        return (x + deger * torch.randn(x.shape, generator=g)).clamp(0, 1)
    if tur == "karanlik":
        return (x * deger).clamp(0, 1)
    raise ValueError(tur)
