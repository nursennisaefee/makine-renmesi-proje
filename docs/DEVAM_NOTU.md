# Devam notu (4 Aralık 2026)

## Durum
- Aşama 0–2 bitti: `notebooks/01` (veri, ikiz hücre sızıntı denetimi, bölmeler) ve `notebooks/02` (baseline + klasik modeller) çalıştırıldı, çıktıları içinde.
- En iyi klasik model: Random Forest, protokol A CV accuracy 0,848 / F1 0,715; protokol B 0,830 / 0,676. Ayrıntı: `results/asama2_ozet.csv`, plan: `docs/PROJE_PLANI.md`.
- Test seti hâlâ kilitli (Aşama 7'ye kadar açılmayacak).

## Sıradaki iş: Aşama 3 — `notebooks/03_onegitimli_gommeler.ipynb` (Colab, GPU)
Amaç: aynı bölmeler ve aynı değerlendirmeyle "aynı sınıflandırıcı, daha iyi öznitelik" karşılaştırması.

1. İlk hücre notebook 01/02'deki Colab hücresinin aynısı (repoyu klonlar, `src/` yolunu ekler; repo private ise Colab Secrets'ta `GITHUB_TOKEN`).
2. `src/ortak.py` kullanılacak: `veri_yukle()`, `bolme_yukle('A'|'B')`, `etiket(meta, 'esik05')`, `degerlendir()`, `gunluge_yaz()`.
3. Gömmeler (dondurulmuş omurga, eğitim yok): DINOv3 ViT-S/16 ve ViT-B/16 (HuggingFace erişim izni gerekebilir; yoksa DINOv2), SigLIP 2, CLIP ViT-B/16, karşılaştırma için ImageNet ResNet-50. Gri görüntü 3 kanala kopyalanır, modelin kendi ön işlemesi kullanılır. Gömmeler Drive'a `.npy` olarak kaydedilir (bağlantı koparsa yeniden hesaplanmaz).
4. Her gömme üzerinde notebook 02'deki `cv_degerlendir` düzeniyle: lojistik regresyon, SVM (RBF), KNN; 5 katlı CV (`cv_fold` sütunu), protokol A ve B, skor = kusurlu sınıf F1. Test satırları kullanılmaz.
5. Grafikler: model × gömme karşılaştırması (A ve B, Deitsch %82,44 / %88,42 çizgileri ve en iyi klasik model RF 0,848), gömmelerin t-SNE/UMAP görüntüsü (renk = etiket, şekil = mono/poli), A→B düşüşü.
6. Sonuçlar `results/asama3_*.csv` ve `results/figures/13_...` olarak kaydedilir; her bölümün altına gerçek sayılarla "Okuma" notu.

## Sonraki aşamalar (plan: `docs/PROJE_PLANI.md`)
Aşama 4 ince ayar (sığ CNN, VGG-19 tekrarı, EfficientNet-B0, ConvNeXt-T, Swin-T) → Aşama 5 ablation/ensemble/eşik → Aşama 6 çoklu seed + Holm, kalibrasyon, bilgi damıtma → Aşama 7 kilitli test → Aşama 8 sunum.
