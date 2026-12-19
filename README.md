# Güneş Hücrelerinde Çatlak Tespiti (ELPV)

Makine Öğrenmesi dersi projesi. Kocaeli Üniversitesi, Doç. Dr. Ayhan Küçükmanisa.

Elektrolüminesans (EL) görüntülerinden güneş hücresinin **kusurlu** mu **sağlam** mı olduğunu tahmin eden üç model karşılaştırılıyor:

| Model | Ailesi | Test accuracy | Test F1 (kusurlu) | Recall |
| --- | --- | --- | --- | --- |
| Baseline (her şeye "sağlam") | — | 0,682 | 0 | 0 |
| **SVM** (el yapımı öznitelikler) | Klasik makine öğrenmesi | 0,824 | 0,696 | 0,633 |
| **EfficientNet-B0** (ince ayar) | Derin öğrenme, CNN | 0,862 | 0,782 | 0,776 |
| **DINOv2 ViT** (ince ayar) | Derin öğrenme, Transformer | **0,916** | **0,866** | **0,857** |

Test: sızıntısız B bölmesi, 660 hücre, bir kez açıldı. Derin modellerde 3 seed ortalaması.
Orijinal makale (Deitsch vd., 2019, rastgele bölme): SVM %82,44, CNN %88,42. Bizim SVM'imiz aynı tür bölmede %82,0 (yeniden üretildi); DINOv2 %90,2.

## Notebook'lar (sırayla)

| Notebook | İçerik | GPU |
| --- | --- | --- |
| [01_veri_ve_bolme](notebooks/01_veri_ve_bolme.ipynb) | EDA, etiketler (0,5 eşiği), ikiz hücre denetimi, dondurulmuş eğitim/test bölmeleri | Hayır |
| [02_svm](notebooks/02_svm.ipynb) | El yapımı öznitelikler (HOG, LBP, GLCM, çatlak, koyu alan, yoğunluk), baseline, SVM C × γ araması, eğitim/doğrulama ve öğrenme eğrileri, öznitelik grupları | Hayır (~10 dk) |
| [03_derin_modeller](notebooks/03_derin_modeller.ipynb) | EfficientNet-B0 ve DINOv2 ince ayarı; kontrollü deneyler E3–E8 (artırma, sınıf ağırlığı, eşik, parlaklık, CLAHE); epoch eğrileri | Eğitim için evet (Colab T4); GPU yoksa kayıtlı sonuçları okur |
| [04_final_test](notebooks/04_final_test.ipynb) | Kilitli test: karşılaştırma, sınıf bazında P/R/F1, karışıklık matrisleri, ROC/PR, eşik, kalibrasyon, gürültü, kararlılık, hata analizi, A/B kıyası | Hayır |
| [00_sunum_demo](notebooks/00_sunum_demo.ipynb) | Sunumda canlı: bir test hücresi seçip üç modelin kararını gösterme; eğitilmiş DINOv2 ile canlı tahmin | Hayır |

**Canlı değişiklik için en hızlı yer:** `02_svm.ipynb` içindeki `AYARLAR` hücresi (C, γ, sınıf ağırlığı). CPU'da birkaç dakikada yeniden çalışır.

## Bölme protokolleri

| | A (literatür) | B (sızıntısız, bütün kararlar burada) |
| --- | --- | --- |
| Test | %25, etiket × tip katmanlı, rastgele (orijinal makale gibi) | %25, grup bazlı (10'luk dosya blokları + ikiz hücre grupları) |
| İkizi eğitimde kalan poli test hücresi | %23,2 | %0 |

## Klasör yapısı

```
notebooks/   Projenin dört adımı + sunum demosu
src/         Ortak kod: ortak.py (veri, etiket, değerlendirme), oznitelikler.py (el yapımı öznitelikler), derin.py (derin model eğitimi)
splits/      Dondurulmuş bölme dosyaları (A ve B), değiştirilmez
results/     Sonuç tabloları ve grafikler (results/figures)
docs/        Plan, savunma rehberi
ekler/       Projenin ilk, geniş sürümündeki ek deneyler (KNN, karar ağacı, Random Forest, MLP, ResNet/CLIP gömmeleri, VGG-19, sığ CNN). Sunumda kullanılmıyor; "başka ne denediniz?" sorusu için saklandı.
```

## Kurulum

```bash
pip install -r requirements.txt
jupyter notebook notebooks/
```

Colab'da her notebook ilk hücrede depoyu klonlayıp paketleri kurar.

## Veri seti ve lisans

- Veri seti: [ELPV](https://github.com/zae-bayern/elpv-dataset), 44 modülden 2.624 adet 300×300 EL hücre görüntüsü. `pip install elpv-dataset` ile yüklenir; görüntüler bu depoya eklenmez.
- ELPV görüntüleri **CC BY-NC-SA 4.0** lisanslıdır.
- Atıf: Buerhop-Lutz vd. (2018), EU PVSEC; Deitsch vd. (2019), *Solar Energy* 185, 455–468.
