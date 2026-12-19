"""
ELPV veri seti: EDA ve ikiz hücre (sızıntı) denetimi  -- Aşama 1

Ne yapar:
  1) Etiket dağılımı (0 / 0,33 / 0,67 / 1), mono/poli kırılımı ve
     üç ikili etiket şemasındaki sınıf sayıları (0,5 eşiği, sıfır eşiği, yalnız kesinler).
  2) Mono/poli tipinin dosya sırasındaki ardışık blokları (modül sırası ipucu).
  3) Poli hücrelerde "ikiz" denetimi: busbar/parmak çizgileri (satır ve sütun
     ortalamaları) çıkarıldıktan sonra kalan tane dokusunun korelasyonu.
     Korelasyon >= ESIK olan çiftler ikiz sayılır.
  4) Orijinal makaledeki gibi rastgele %75/%25 (etiket+tip katmanlı) bölmede,
     ikizi eğitimde kalan poli test hücrelerinin oranı (20 tekrar).
  5) İkiz gruplarını results/ikiz_gruplari.csv dosyasına yazar (protokol B için).

Kullanım (Colab veya yerel):
  pip install elpv-dataset numpy pillow
  python analysis/elpv_eda_ikiz_denetimi.py

Not: ESIK = 0.9 sezgiseldir; sunumdan önce örnek çiftleri gözle kontrol edin.
Mono hücrelerde doku düz olduğu için bu yöntem ikiz bulamaz.
"""
import collections
import csv
import os

import numpy as np
from PIL import Image
from elpv_dataset.utils import load_dataset

ESIK = 0.9          # ikiz sayılmak için doku korelasyonu eşiği
BLOK = 60           # ardışık blok boyutu (yaklaşık bir modül)
TEKRAR = 20         # rastgele bölme simülasyonu tekrar sayısı
SEED = 42
CIKTI_KLASORU = "results"


def etiket_dagilimi(proba, types):
    print(f"Toplam hücre: {len(proba)}")
    for ad, maske in [("tümü", np.ones(len(proba), bool)),
                      ("mono", types == "mono"), ("poly", types == "poly")]:
        sayim = collections.Counter(np.round(proba[maske], 4))
        print(f"  {ad:5s} n={maske.sum():4d}  " +
              "  ".join(f"{k:.2f}:{v}" for k, v in sorted(sayim.items())))
    print("İkili etiket şemaları (sağlam / kusurlu):")
    print(f"  0,5 eşiği      : {(proba < .5).sum()} / {(proba >= .5).sum()}")
    print(f"  sıfır eşiği    : {(proba == 0).sum()} / {(proba > 0).sum()}")
    kesin = (proba == 0) | (proba == 1)
    print(f"  yalnız kesinler: {(proba == 0).sum()} / {(proba == 1).sum()}"
          f"  (toplam {kesin.sum()} hücre)")


def tip_bloklari(types):
    bloklar, onceki, n = [], str(types[0]), 0
    for t in map(str, types):
        if t == onceki:
            n += 1
        else:
            bloklar.append((onceki, n)); onceki, n = t, 1
    bloklar.append((onceki, n))
    print(f"Mono/poli ardışık blokları ({len(bloklar)}): {bloklar}")


def doku_ozniteligi(img):
    """Busbar ve parmak çizgilerini (satır/sütun yapısı) çıkarıp tane dokusunu bırakır."""
    a = np.asarray(Image.fromarray(img).convert("L").resize((150, 150), Image.BILINEAR),
                   dtype=np.float32)[15:-15, 15:-15]
    a = a - a.mean(1, keepdims=True) - a.mean(0, keepdims=True) + a.mean()
    v = a.flatten()
    return (v - v.mean()) / (v.std() + 1e-6)


def ikiz_denetimi(images, proba, types):
    idx = np.where(types == "poly")[0]
    X = np.stack([doku_ozniteligi(images[i]) for i in idx])
    C = X @ X.T / X.shape[1]
    np.fill_diagonal(C, -1)

    iu = np.triu_indices(len(idx), 1)
    m = C[iu] >= ESIK
    pi, pj = idx[iu[0][m]], idx[iu[1][m]]
    hucreler = set(pi) | set(pj)
    y = (proba >= .5).astype(int)
    fark = pj - pi

    print(f"\nİkiz denetimi (poli, korelasyon >= {ESIK}):")
    print(f"  ikiz çifti: {m.sum()}  "
          f"(1-3 dosya arayla: {(fark <= 3).sum()}, tam 542 arayla: {(fark == 542).sum()}, "
          f"diğer: {((fark > 3) & (fark != 542)).sum()})")
    print(f"  ikizi olan poli hücre: {len(hucreler)} / {len(idx)} "
          f"(%{100 * len(hucreler) / len(idx):.1f})")
    print(f"  ikizlerin aynı ikili etiketi taşıma oranı: %{100 * (y[pi] == y[pj]).mean():.1f}")

    # bağlı bileşenler = ikiz grupları
    ebeveyn = {h: h for h in hucreler}

    def bul(x):
        while ebeveyn[x] != x:
            ebeveyn[x] = ebeveyn[ebeveyn[x]]; x = ebeveyn[x]
        return x
    for a, b in zip(pi, pj):
        ebeveyn[bul(a)] = bul(b)
    grup = {h: bul(h) for h in hucreler}
    print(f"  ikiz grubu sayısı: {len(set(grup.values()))}")

    # rastgele %75/%25 katmanlı bölme simülasyonu (orijinal makaledeki gibi)
    komsu = collections.defaultdict(set)
    for a, b in zip(pi, pj):
        komsu[a].add(b); komsu[b].add(a)
    N = len(proba)
    katman = np.array([f"{p:.4f}_{t}" for p, t in zip(proba, types)])
    rng = np.random.default_rng(SEED)
    oranlar = []
    for _ in range(TEKRAR):
        test = np.zeros(N, bool)
        for k in np.unique(katman):
            ii = np.where(katman == k)[0]; rng.shuffle(ii)
            test[ii[:int(round(.25 * len(ii)))]] = True
        tp = [i for i in np.where(test)[0] if types[i] == "poly"]
        sizan = [i for i in tp if any(not test[j] for j in komsu.get(i, ()))]
        oranlar.append(len(sizan) / len(tp))
    print(f"  rastgele %75/%25 bölmede ikizi eğitimde kalan poli test hücresi: "
          f"%{100 * np.mean(oranlar):.1f} (std {100 * np.std(oranlar):.1f}, {TEKRAR} tekrar)")
    blk = np.arange(N) // BLOK
    print(f"  {BLOK}'lık ardışık blokların ayıramadığı ikiz çifti: "
          f"%{100 * np.mean(blk[pi] != blk[pj]):.1f}")
    return grup


def main():
    images, proba, types = load_dataset()
    types = np.asarray(types)
    etiket_dagilimi(proba, types)
    tip_bloklari(types)
    grup = ikiz_denetimi(images, proba, types)

    os.makedirs(CIKTI_KLASORU, exist_ok=True)
    yol = os.path.join(CIKTI_KLASORU, "ikiz_gruplari.csv")
    with open(yol, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["hucre_indeksi", "dosya", "ikiz_grubu", "blok_60", "olasilik", "tip"])
        for i in range(len(proba)):
            g = grup.get(i, "")
            w.writerow([i, f"cell{i + 1:04d}.png", g, i // BLOK, round(float(proba[i]), 4), types[i]])
    print(f"\nİkiz grupları yazıldı: {yol}")


if __name__ == "__main__":
    main()
