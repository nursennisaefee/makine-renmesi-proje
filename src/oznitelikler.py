"""
El yapımı öznitelikler (Aşama 2; Aşama 5'teki füzyonda tekrar kullanılır).

Gruplar (sütun ön ekleri):
  hog_     Yönlü gradyan histogramı (HOG): kenar/çizgi yapısı
  lbp_     Yerel ikili örüntü (LBP), üç ölçek: doku
  glcm_    Gri seviye eş-oluşum matrisi (GLCM): doku istatistikleri (hocanın 2018 LCD çalışmasındaki öznitelik)
  catlak_  Çatlağa özgü: Sato sırt filtresi + iskelet + Hough çizgileri + yön enerjisi
  koyu_    Elektriksel olarak kopmuş koyu bölgeler
  yog_     Genel yoğunluk istatistikleri

Hiçbir öznitelik etikete bakılarak ayarlanmaz; eşikler sabittir. Ölçekleme modelin
pipeline'ı içinde, yalnızca eğitim katlarına fit edilir.
"""
import numpy as np
import pandas as pd
from PIL import Image
from joblib import Parallel, delayed
from scipy import ndimage as ndi
from skimage.feature import hog, local_binary_pattern, graycomatrix, graycoprops
from skimage.filters import sato, sobel_h, sobel_v
from skimage.measure import label
from skimage.morphology import skeletonize, remove_small_objects
from skimage.transform import probabilistic_hough_line


def _kucukleri_sil(ikili, en_fazla):
    """En fazla `en_fazla` pikselden oluşan bileşenleri siler; scikit-image'in eski ve yeni sürümlerinde aynı sonuç.

    Yeni sürüm (>= 0.26) max_size=n ile "<= n olanları sil"; eski sürüm min_size=n+1 ile "< n+1 olanları sil".
    """
    try:
        return remove_small_objects(ikili, max_size=en_fazla)
    except TypeError:
        return remove_small_objects(ikili, min_size=en_fazla + 1)

BOYUT = 150          # çatlak/doku öznitelikleri için çalışma çözünürlüğü
KENAR = 8            # hücre kenarı maskesi (piksel)


def _yeniden_boyutla(img, boyut):
    return np.asarray(Image.fromarray(img).resize((boyut, boyut), Image.BILINEAR), dtype=np.float32)


def normalize_et(img):
    """150x150'e küçültür ve hücre içi medyana bölerek parlaklığı normalize eder (1.0 = tipik parlaklık)."""
    a = _yeniden_boyutla(img, BOYUT)
    return a / (np.median(a[10:-10, 10:-10]) + 1e-6)


def busbar_maskesi(a):
    """Busbar satırlarını (ortalaması medyanın %85'inin altında kalan yatay şeritler) ve kenarları maskeler."""
    profil = a[:, 10:-10].mean(1)
    satir = profil / np.median(profil) < 0.85
    satir = ndi.binary_dilation(satir, iterations=2)
    m = np.zeros_like(a, bool)
    m[satir, :] = True
    m[:KENAR, :] = m[-KENAR:, :] = True
    m[:, :KENAR] = m[:, -KENAR:] = True
    return m


def catlak_ozellikleri(a, maske):
    """Sato sırt filtresiyle koyu ince çizgileri (çatlak adayları) bulur; uzunluk, düzlük ve yön bilgisi çıkarır."""
    R = sato(a, sigmas=(1, 2), black_ridges=True)
    R[maske] = 0
    o = {"r_ort": R.mean(), "r_std": R.std(), "r_p95": np.percentile(R, 95),
         "r_p99": np.percentile(R, 99), "r_maks": R.max()}
    for t in (0.02, 0.03, 0.05):
        o[f"r_oran_{t}"] = (R > t).mean()

    B = _kucukleri_sil(R > 0.03, 20)
    S = skeletonize(B)
    etiket_, n = label(S, return_num=True, connectivity=2)
    boylar = np.bincount(etiket_.ravel())[1:] if n else np.array([0])
    o.update({"iskelet_uzunluk": S.sum(), "iskelet_parca": n, "iskelet_en_uzun": boylar.max()})

    # Hough: uzun düz çizgiler (çatlak) vs kıvrımlı kısa çizgiler (poli tane sınırları)
    cizgiler = probabilistic_hough_line(S, threshold=10, line_length=25, line_gap=3, rng=0)
    uz, aci = [], []
    for (x0, y0), (x1, y1) in cizgiler:
        uz.append(np.hypot(x1 - x0, y1 - y0))
        aci.append(abs(np.degrees(np.arctan2(y1 - y0, x1 - x0))) % 180)
    uz, aci = np.array(uz), np.array(aci)
    yatay = (aci < 20) | (aci > 160)
    dikey = (aci > 70) & (aci < 110)
    capraz = ~yatay & ~dikey
    o.update({"hough_sayi": len(uz), "hough_toplam": uz.sum() if len(uz) else 0.0,
              "hough_maks": uz.max() if len(uz) else 0.0,
              "hough_capraz": uz[capraz].sum() if len(uz) else 0.0,
              "hough_dikey": uz[dikey].sum() if len(uz) else 0.0,
              "hough_yatay": uz[yatay].sum() if len(uz) else 0.0})

    # Sırt yanıtıyla ağırlıklı yön enerjisi (yatay / dikey / çapraz)
    gy, gx = sobel_h(ndi.gaussian_filter(a, 1)), sobel_v(ndi.gaussian_filter(a, 1))
    teta = (np.degrees(np.arctan2(gy, gx)) + 180) % 180     # gradyan yönü; çizgi yönüne diktir
    w = R / (R.sum() + 1e-9)
    o["yon_yatay_cizgi"] = w[(teta > 70) & (teta < 110)].sum()
    o["yon_dikey_cizgi"] = w[(teta < 20) | (teta > 160)].sum()
    o["yon_capraz_cizgi"] = 1 - o["yon_yatay_cizgi"] - o["yon_dikey_cizgi"]
    return o, R, S


def koyu_ozellikleri(a, maske):
    """Elektriksel olarak kopmuş bölgeler EL görüntüsünde koyu görünür."""
    ic = ~maske
    o = {}
    for t in (0.5, 0.7, 0.85):
        o[f"oran_{t}"] = ((a < t) & ic).sum() / ic.sum()
    k = (a < 0.7) & ic
    etk, n = label(k, return_num=True)
    o["en_buyuk_bolge"] = (np.bincount(etk.ravel())[1:].max() / ic.sum()) if n else 0.0
    o["bolge_sayisi"] = n
    return o


def yogunluk_ozellikleri(img, a):
    ham = _yeniden_boyutla(img, BOYUT)[KENAR:-KENAR, KENAR:-KENAR]
    return {"ham_ort": ham.mean(), "ham_std": ham.std(), "ham_p5": np.percentile(ham, 5),
            "ham_p50": np.percentile(ham, 50), "ham_p95": np.percentile(ham, 95),
            "norm_std": a[KENAR:-KENAR, KENAR:-KENAR].std()}


def hog_ozellikleri(img):
    a = _yeniden_boyutla(img, 128) / 255.0
    return hog(a, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), feature_vector=True)


def lbp_ozellikleri(img):
    a = _yeniden_boyutla(img, BOYUT).astype(np.uint8)
    cikti = []
    for P, R in ((8, 1), (16, 2), (24, 3)):
        kod = local_binary_pattern(a, P, R, method="uniform")
        h, _ = np.histogram(kod[KENAR:-KENAR, KENAR:-KENAR], bins=P + 2, range=(0, P + 2), density=True)
        cikti.append(h)
    return np.concatenate(cikti)


def glcm_ozellikleri(img):
    a = _yeniden_boyutla(img, BOYUT)[KENAR:-KENAR, KENAR:-KENAR]
    q = np.clip((a / 256 * 32).astype(np.uint8), 0, 31)          # 32 gri seviye
    P = graycomatrix(q, distances=[1, 3, 5], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                     levels=32, symmetric=True, normed=True)
    o = {}
    for ozellik in ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"):
        d = graycoprops(P, ozellik)                       # (mesafe, açı)
        for i, mesafe in enumerate((1, 3, 5)):
            o[f"{ozellik}_d{mesafe}"] = d[i].mean()          # açılar üzerinden ortalama
    return o


def tek_goruntu(img):
    a = normalize_et(img)
    m = busbar_maskesi(a)
    c, _, _ = catlak_ozellikleri(a, m)
    o = {f"catlak_{k}": v for k, v in c.items()}
    o.update({f"koyu_{k}": v for k, v in koyu_ozellikleri(a, m).items()})
    o.update({f"yog_{k}": v for k, v in yogunluk_ozellikleri(img, a).items()})
    o.update({f"glcm_{k}": v for k, v in glcm_ozellikleri(img).items()})
    o.update({f"lbp_{i}": v for i, v in enumerate(lbp_ozellikleri(img))})
    o.update({f"hog_{i}": v for i, v in enumerate(hog_ozellikleri(img))})
    return o


def tum_oznitelikler(goruntuler, n_jobs=-1):
    """Tüm görüntüler için öznitelik tablosu (satır = hücre)."""
    satirlar = Parallel(n_jobs=n_jobs, batch_size=32)(delayed(tek_goruntu)(g) for g in goruntuler)
    return pd.DataFrame(satirlar).astype(np.float32)


GRUPLAR = ("hog", "lbp", "glcm", "catlak", "koyu", "yog")


def grup_sutunlari(df, gruplar):
    return [c for c in df.columns if c.split("_")[0] in gruplar]
