"""
Ortak altyapı (Aşama 0) — bütün notebook'lar bu modülü kullanır.

Amaç: her deneyin aynı veriyle, aynı bölmeyle, aynı metrik koduyla
değerlendirilmesi ve her koşunun deney günlüğüne yazılması.
Böylece modeller arasındaki farklar adil ve tekrarlanabilir olur.
"""
import csv
import datetime as _dt
import json
import os
import platform
import random

import numpy as np
import pandas as pd
from sklearn import metrics as skm

# ----------------------------------------------------------------------------
# Yollar ve sabitler
# ----------------------------------------------------------------------------
KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BOLME_KLASORU = os.path.join(KOK, "splits")
SONUC_KLASORU = os.path.join(KOK, "results")
SEKIL_KLASORU = os.path.join(SONUC_KLASORU, "figures")
GUNLUK_DOSYASI = os.path.join(SONUC_KLASORU, "deney_gunlugu.csv")

SEEDLER = [42, 43, 44]          # tüm çoklu-seed deneyleri bu üç değeri kullanır
ANA_SEED = 42                   # bölmeler ve tek seed'li denemeler
ETIKET_SEMALARI = ("esik05", "sifir", "kesin", "dort")

for _k in (BOLME_KLASORU, SONUC_KLASORU, SEKIL_KLASORU):
    os.makedirs(_k, exist_ok=True)


# ----------------------------------------------------------------------------
# Tekrarlanabilirlik
# ----------------------------------------------------------------------------
def tohum_ayarla(seed=ANA_SEED):
    """Python, NumPy ve (varsa) PyTorch rastgeleliğini sabitler."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def surumleri_kaydet(dosya=os.path.join(SONUC_KLASORU, "surumler.txt")):
    """Python ve kütüphane sürümlerini kaydeder (ders slayt 75: reporting checklist)."""
    satirlar = [f"tarih: {_dt.datetime.now().isoformat(timespec='seconds')}",
                f"python: {platform.python_version()}", f"platform: {platform.platform()}"]
    for paket in ["numpy", "pandas", "sklearn", "skimage", "matplotlib", "PIL",
                  "torch", "torchvision", "timm", "transformers"]:
        try:
            mod = __import__(paket)
            satirlar.append(f"{paket}: {getattr(mod, '__version__', '?')}")
        except ImportError:
            pass
    with open(dosya, "w") as f:
        f.write("\n".join(satirlar) + "\n")
    return satirlar


# ----------------------------------------------------------------------------
# Veri
# ----------------------------------------------------------------------------
def veri_yukle():
    """ELPV'yi yükler.

    Dönen değerler:
      goruntuler: (2624, 300, 300) uint8
      meta: DataFrame [idx, dosya, olasilik, tip, sinif4]
            sinif4: 0,1,2,3  (olasılık 0, 1/3, 2/3, 1)
    """
    from elpv_dataset.utils import load_dataset
    goruntuler, olasilik, tip = load_dataset()
    meta = pd.DataFrame({
        "idx": np.arange(len(olasilik)),
        "dosya": [f"cell{i + 1:04d}.png" for i in range(len(olasilik))],
        "olasilik": np.round(olasilik.astype(float), 4),
        "tip": np.asarray(tip).astype(str),
    })
    meta["sinif4"] = np.round(meta["olasilik"] * 3).astype(int)
    return goruntuler, meta


def etiket(meta, sema="esik05"):
    """Etiket şeması uygular. (y, maske) döndürür; maske=False olan hücreler o şemada kullanılmaz.

    esik05 : olasılık >= 0,5 kusurlu            (ana görev; orijinal makaleyle kıyas)
    sifir  : olasılık > 0 kusurlu               (temkinli ikili şema)
    kesin  : yalnızca 0 ve 1; 0,33 ve 0,67 dışlanır
    dort   : 4 sınıf şiddet (0, 1, 2, 3)       (ikincil görev, macro-F1)
    """
    p = meta["olasilik"].to_numpy()
    maske = np.ones(len(p), bool)
    if sema == "esik05":
        y = (p >= 0.5).astype(int)
    elif sema == "sifir":
        y = (p > 0).astype(int)
    elif sema == "kesin":
        maske = np.isin(p, [0.0, 1.0])
        y = (p == 1.0).astype(int)
    elif sema == "dort":
        y = meta["sinif4"].to_numpy()
    else:
        raise ValueError(f"bilinmeyen şema: {sema}")
    return y, maske


def bolme_yukle(protokol="A"):
    """Dondurulmuş bölme dosyasını okur (splits/bolme_A.csv veya bolme_B.csv).

    Sütunlar: idx, grup, kume ('egitim'/'test'), cv_fold (eğitimde 0-4, testte -1),
              dogrulama (1 = derin modeller için ayrılan %15'lik doğrulama alt kümesi)
    """
    yol = os.path.join(BOLME_KLASORU, f"bolme_{protokol}.csv")
    return pd.read_csv(yol)


# ----------------------------------------------------------------------------
# Değerlendirme
# ----------------------------------------------------------------------------
def ece(y, p, n_bin=10):
    """Expected Calibration Error (ikili, pozitif sınıf olasılığı üzerinden, eşit genişlikli kutular)."""
    y, p = np.asarray(y), np.asarray(p)
    kenarlar = np.linspace(0, 1, n_bin + 1)
    toplam = 0.0
    for a, b in zip(kenarlar[:-1], kenarlar[1:]):
        m = (p > a) & (p <= b) if a > 0 else (p >= a) & (p <= b)
        if m.any():
            toplam += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(toplam)


def degerlendir(y, p, esik=0.5):
    """İkili değerlendirme. y: 0/1 gerçek etiket, p: kusurlu (1) sınıf olasılığı.

    Pozitif sınıf = kusurlu. Tüm projede aynı fonksiyon kullanılır.
    """
    y, p = np.asarray(y).astype(int), np.asarray(p, dtype=float)
    tahmin = (p >= esik).astype(int)
    tn, fp, fn, tp = skm.confusion_matrix(y, tahmin, labels=[0, 1]).ravel()
    sonuc = {
        "accuracy": skm.accuracy_score(y, tahmin),
        "balanced_accuracy": skm.balanced_accuracy_score(y, tahmin),
        "precision": skm.precision_score(y, tahmin, zero_division=0),
        "recall": skm.recall_score(y, tahmin, zero_division=0),
        "f1": skm.f1_score(y, tahmin, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        "roc_auc": skm.roc_auc_score(y, p) if len(np.unique(y)) > 1 else np.nan,
        "pr_auc": skm.average_precision_score(y, p) if len(np.unique(y)) > 1 else np.nan,
        "ece": ece(y, p),
        "brier": skm.brier_score_loss(y, p),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp), "esik": esik,
    }
    return {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in sonuc.items()}


def degerlendir_cok_sinif(y, olasiliklar):
    """4 sınıf şiddet görevi. olasiliklar: (n, 4)."""
    y = np.asarray(y)
    tahmin = np.asarray(olasiliklar).argmax(1)
    return {
        "accuracy": float(skm.accuracy_score(y, tahmin)),
        "macro_f1": float(skm.f1_score(y, tahmin, average="macro", zero_division=0)),
        "weighted_f1": float(skm.f1_score(y, tahmin, average="weighted", zero_division=0)),
        "balanced_accuracy": float(skm.balanced_accuracy_score(y, tahmin)),
        "mae_seviye": float(np.abs(y - tahmin).mean()),
    }


def ozetle(sonuclar, anahtarlar=("accuracy", "f1", "recall", "precision", "roc_auc", "pr_auc")):
    """Fold/seed sonuç listesini 'ortalama ± std' tablosuna çevirir."""
    df = pd.DataFrame(sonuclar)
    return pd.DataFrame({k: [f"{df[k].mean():.4f} ± {df[k].std(ddof=1):.4f}"]
                         for k in anahtarlar if k in df})


# ----------------------------------------------------------------------------
# Deney günlüğü
# ----------------------------------------------------------------------------
GUNLUK_SUTUNLARI = ["zaman", "deney_no", "asama", "model", "protokol", "sema", "seed", "fold",
                    "kume", "parametreler", "accuracy", "balanced_accuracy", "precision", "recall",
                    "f1", "specificity", "roc_auc", "pr_auc", "ece", "brier", "macro_f1", "not"]


def gunluge_yaz(deney_no, asama, model, protokol, sema, seed, fold, kume, parametreler, metrikler, not_=""):
    """Her koşuyu results/deney_gunlugu.csv dosyasına bir satır olarak ekler."""
    yeni = not os.path.exists(GUNLUK_DOSYASI)
    satir = {"zaman": _dt.datetime.now().isoformat(timespec="seconds"), "deney_no": deney_no,
             "asama": asama, "model": model, "protokol": protokol, "sema": sema, "seed": seed,
             "fold": fold, "kume": kume, "parametreler": json.dumps(parametreler, ensure_ascii=False),
             "not": not_}
    for k in GUNLUK_SUTUNLARI:
        if k in metrikler:
            satir[k] = round(float(metrikler[k]), 6)
    with open(GUNLUK_DOSYASI, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=GUNLUK_SUTUNLARI)
        if yeni:
            w.writeheader()
        w.writerow(satir)
