"""Aşama 4–5 derin öğrenme yardımcıları: veri, model, eğitim döngüsü, tahmin.

Notebook'lar yalnızca bu fonksiyonları çağırır; böylece notebook kısa ve okunur kalır.
"""
import copy
import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import precision_recall_curve

import ortak

IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))   # ImageNet ortalama ve std (RGB)


# ---------------------------------------------------------------- veri
def kucult(goruntuler, boyut):
    """(N, 300, 300) uint8 görüntüleri bir kez (N, 1, boyut, boyut) uint8 tensöre küçültür."""
    x = torch.from_numpy(goruntuler).unsqueeze(1).float()
    parcalar = [F.interpolate(x[i:i + 256], size=(boyut, boyut), mode="bilinear",
                              antialias=True, align_corners=False) for i in range(0, len(x), 256)]
    return torch.cat(parcalar).round().clamp(0, 255).to(torch.uint8)


def clahe_uygula(goruntuler, clip_limit=0.01):
    """CLAHE (bölgesel kontrast eşitleme): her hücrenin ince çatlak ve koyu bölgelerini belirginleştirir."""
    from skimage.exposure import equalize_adapthist
    return np.stack([(equalize_adapthist(g, clip_limit=clip_limit) * 255).round().astype(np.uint8) for g in goruntuler])


class HucreVeri(torch.utils.data.Dataset):
    """Bir hücre görüntüsü ve etiketi döndürür; istenirse veri artırma uygular."""

    def __init__(self, X, y, idx, artirma=False, parlaklik=False):
        self.X, self.y, self.idx, self.artirma = X, torch.as_tensor(y, dtype=torch.float32), np.asarray(idx), artirma
        self.parlaklik = parlaklik

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = self.idx[i]
        x = self.X[j].float().div(255)                                      # [0, 1] aralığı
        if self.artirma:
            # Etiketi bozmayan dönüşümler: 90°'nin katları kadar döndürme + yatay çevirme.
            # Hücre karedir; çatlak döndürülünce de çatlaktır.
            x = torch.rot90(x, int(torch.randint(4, (1,))), dims=(1, 2))
            if torch.rand(1).item() < 0.5:
                x = torch.flip(x, dims=(2,))
        if self.parlaklik:
            # Pozlama farklarını taklit: kontrast ve parlaklık rastgele ±%20
            kontrast, parlak = 0.8 + 0.4 * torch.rand(1).item(), 0.8 + 0.4 * torch.rand(1).item()
            x = ((x - x.mean()) * kontrast + x.mean() * parlak).clamp(0, 1)
        return x, self.y[j]


# ---------------------------------------------------------------- model
class Siniflandirici(nn.Module):
    """Önceden eğitilmiş gövde + tek çıkışlı doğrusal baş (logit; sigmoid → kusur olasılığı)."""

    def __init__(self, govde, oz_boyutu, ileri):
        super().__init__()
        self.govde, self.ileri = govde, ileri
        self.bas = nn.Linear(oz_boyutu, 1)
        self.register_buffer("ort", torch.tensor(IMAGENET[0]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET[1]).view(1, 3, 1, 1))

    def forward(self, x):                                                   # x: (B, 1, H, W), [0, 1]
        x = (x.repeat(1, 3, 1, 1) - self.ort) / self.std                    # gri → 3 kanal, ImageNet normalizasyonu
        return self.bas(self.ileri(self.govde, x)).squeeze(1)


class SigCNN(nn.Module):
    """Sıfırdan eğitilen küçük CNN: 4 blok (konv. 3×3 → BatchNorm → ReLU → maks. havuzlama), sonra küresel ortalama."""

    def __init__(self, kanallar=(32, 64, 128, 256)):
        super().__init__()
        katmanlar, onceki = [], 3
        for k in kanallar:
            katmanlar += [nn.Conv2d(onceki, k, 3, padding=1, bias=False), nn.BatchNorm2d(k),
                          nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            onceki = k
        self.ag = nn.Sequential(*katmanlar, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3))
        self.cikis = kanallar[-1]

    def forward(self, x):
        return self.ag(x)


def model_olustur(ad, onegitimli=True, hf_token=None):
    """ad: 'sig_cnn' | 'vgg19' | 'efficientnet_b0' | 'dinov2_vit' | 'dinov3_vit'.

    onegitimli=False yalnızca hızlı deneme içindir (sığ CNN her durumda sıfırdan başlar).
    """
    if ad == "sig_cnn":
        govde = SigCNN()
        return Siniflandirici(govde, govde.cikis, lambda g, x: g(x))
    if ad == "vgg19":                                                       # orijinal ELPV makalesinin modeli
        import torchvision
        w = torchvision.models.VGG19_Weights.IMAGENET1K_V1 if onegitimli else None
        m = torchvision.models.vgg19(weights=w)
        govde = nn.Sequential(m.features, m.avgpool, nn.Flatten(), *list(m.classifier.children())[:-1])
        return Siniflandirici(govde, 4096, lambda g, x: g(x))
    if ad == "efficientnet_b0":
        import torchvision
        w = torchvision.models.EfficientNet_B0_Weights.IMAGENET1K_V1 if onegitimli else None
        m = torchvision.models.efficientnet_b0(weights=w)
        govde = nn.Sequential(m.features, m.avgpool, nn.Flatten(), nn.Dropout(0.2))
        return Siniflandirici(govde, 1280, lambda g, x: g(x))
    if ad in ("dinov2_vit", "dinov3_vit"):
        from transformers import AutoModel, Dinov2Config, Dinov2Model
        if onegitimli:
            kimlik = "facebook/dinov2-base" if ad == "dinov2_vit" else "facebook/dinov3-vitb16-pretrain-lvd1689m"
            govde = AutoModel.from_pretrained(kimlik, token=hf_token)
        else:                                                               # küçük, rastgele ağırlıklı ViT (yalnız deneme)
            govde = Dinov2Model(Dinov2Config(hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                                             intermediate_size=64, patch_size=14, image_size=56))
        return Siniflandirici(govde, govde.config.hidden_size, lambda g, x: g(pixel_values=x).pooler_output)
    raise ValueError(ad)


# ---------------------------------------------------------------- eğitim ve tahmin
@torch.no_grad()
def tahmin(model, yukleyici, cihaz):
    """Olasılıkları ve (ağırlıksız) ortalama ikili çapraz entropi kaybını döndürür."""
    model.eval()
    logitler, etiketler = [], []
    for xb, yb in yukleyici:
        with torch.autocast("cuda", dtype=torch.float16, enabled=(cihaz == "cuda")):
            logitler.append(model(xb.to(cihaz)).float().cpu())
        etiketler.append(yb)
    z, t = torch.cat(logitler), torch.cat(etiketler)
    return torch.sigmoid(z).numpy(), F.binary_cross_entropy_with_logits(z, t).item()


def egit(model, X, y, egitim_idx, dogrulama_idx, ayar, cihaz):
    """Bir modeli eğitir; doğrulama kaybı en düşük epoch'un ağırlıklarına geri döner (erken durdurma).

    ayar: seed, lr, epoch, batch, weight_decay, sabir, artirma (bool), sinif_agirligi (bool), isci (DataLoader)
    dogrulama_idx=None: son eğitim. Doğrulama yok; tam ayar['epoch'] kadar eğitilir, son ağırlıklar kalır
    (epoch sayısı daha önce doğrulamada seçilmiş olmalı).
    Döndürür: epoch geçmişi (DataFrame), en iyi epoch, o epoch'taki doğrulama olasılıkları (son eğitimde None).
    """
    ortak.tohum_ayarla(ayar["seed"])
    uretec = torch.Generator().manual_seed(ayar["seed"])
    dl_e = torch.utils.data.DataLoader(HucreVeri(X, y, egitim_idx, ayar["artirma"], ayar.get("parlaklik", False)),
                                       batch_size=ayar["batch"],
                                       shuffle=True, drop_last=True, generator=uretec,
                                       num_workers=ayar.get("isci", 2), pin_memory=(cihaz == "cuda"))
    dl_d = None if dogrulama_idx is None else torch.utils.data.DataLoader(
        HucreVeri(X, y, dogrulama_idx), batch_size=64, num_workers=ayar.get("isci", 2))
    model = model.to(cihaz)

    # Önceden eğitilmiş gövdeye küçük öğrenme oranı (öğrenileni bozmamak için), yeni başa bas_carpani katı.
    # Sıfırdan eğitilen modelde (sığ CNN) bas_carpani = 1.
    opt = torch.optim.AdamW([{"params": model.govde.parameters(), "lr": ayar["lr"]},
                             {"params": model.bas.parameters(), "lr": ayar["lr"] * ayar.get("bas_carpani", 10)}],
                            weight_decay=ayar["weight_decay"])
    adim, isinma = ayar["epoch"] * len(dl_e), len(dl_e)                    # 1 epoch ısınma, sonra kosinüs azalma
    plan = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / isinma if s < isinma else 0.5 * (1 + math.cos(math.pi * (s - isinma) / max(1, adim - isinma))))

    # Sınıf ağırlığı: kusurlu örneklerin kaybı (sağlam sayısı / kusurlu sayısı) kadar büyütülür.
    pos_w = None
    if ayar["sinif_agirligi"]:
        ye = y[egitim_idx]
        pos_w = torch.tensor((ye == 0).sum() / (ye == 1).sum(), dtype=torch.float32, device=cihaz)
    kayip_f = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    olcek = torch.amp.GradScaler("cuda", enabled=(cihaz == "cuda"))

    gecmis, en_iyi, sabir = [], (math.inf, None, 0, None), 0
    for ep in range(1, ayar["epoch"] + 1):
        model.train()
        t0, toplam, n = time.time(), 0.0, 0
        for xb, yb in dl_e:
            xb, yb = xb.to(cihaz, non_blocking=True), yb.to(cihaz)
            with torch.autocast("cuda", dtype=torch.float16, enabled=(cihaz == "cuda")):
                kayip = kayip_f(model(xb).float(), yb)
            opt.zero_grad(set_to_none=True)
            olcek.scale(kayip).backward()
            olcek.step(opt)
            olcek.update()
            plan.step()
            toplam, n = toplam + kayip.item() * len(yb), n + len(yb)
        if dl_d is None:                                                    # son eğitim: doğrulama yok
            gecmis.append({"epoch": ep, "egitim_kayip": toplam / n, "sure_sn": round(time.time() - t0, 1)})
            continue
        p_d, kayip_d = tahmin(model, dl_d, cihaz)
        m = ortak.degerlendir(y[dogrulama_idx], p_d)
        gecmis.append({"epoch": ep, "egitim_kayip": toplam / n, "dogrulama_kayip": kayip_d,
                       "dogrulama_f1": m["f1"], "dogrulama_recall": m["recall"],
                       "dogrulama_acc": m["accuracy"], "sure_sn": round(time.time() - t0, 1)})
        if kayip_d < en_iyi[0]:
            en_iyi, sabir = (kayip_d, copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()}), ep, p_d), 0
        else:
            sabir += 1
            if sabir >= ayar["sabir"]:
                break
    if dl_d is None:
        return pd.DataFrame(gecmis), ayar["epoch"], None
    model.load_state_dict(en_iyi[1])
    return pd.DataFrame(gecmis), en_iyi[2], en_iyi[3]


def olasilik(model, X, idx, cihaz, batch=64):
    """Verilen hücreler için kusur olasılıkları (X: kucult çıktısı, uint8)."""
    y_bos = np.zeros(len(X), dtype=np.float32)
    dl = torch.utils.data.DataLoader(HucreVeri(X, y_bos, idx), batch_size=batch)
    return tahmin(model, dl, cihaz)[0]


def esik_sec(y, p, hedef_recall=0.90):
    """Recall >= hedef koşulunu sağlayan eşikler içinde precision'ı en yüksek olanı seçer."""
    precision, recall, esikler = precision_recall_curve(y, p)
    uygun = np.where(recall[:-1] >= hedef_recall)[0]
    if len(uygun) == 0:
        return 0.5
    return float(esikler[uygun[np.argmax(precision[uygun])]])


def boyut_ve_hiz(model, cihaz, boyut, tekrar=20):
    """Parametre sayısı (milyon) ve tek görüntü için ortalama çıkarım süresi (ms)."""
    model = model.to(cihaz).eval()
    x = torch.rand(1, 1, boyut, boyut, device=cihaz)
    with torch.no_grad():
        for _ in range(3):
            model(x)
        if cihaz == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(tekrar):
            model(x)
        if cihaz == "cuda":
            torch.cuda.synchronize()
    return sum(p.numel() for p in model.parameters()) / 1e6, (time.time() - t0) / tekrar * 1000
