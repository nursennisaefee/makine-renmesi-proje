# 19 Aralık güncellemesi: proje 3 modele sadeleştirildi

- Sunulan modeller: **SVM** (el yapımı öznitelikler), **EfficientNet-B0** ve **DINOv2** (ince ayar). Gerekçe: ekip her şeyi derinlemesine anlatabilsin; hoca 3 model istedi.
- Yeni notebook'lar: `01_veri_ve_bolme` (eski 01'in k-means'siz hâli), `02_svm` (yerelde çalıştırıldı), `03_derin_modeller` (GPU yoksa `results/asama4_ozet.csv` okur), `04_final_test` (kayıtlı test olasılıklarından), `00_sunum_demo` (3 model).
- Eski notebook'lar ve grafikler `ekler/` klasöründe (silinmedi).
- Yeni sonuç dosyaları: `results/svm_grid_B.csv`, `svm_cv_ozet.csv`, `svm_cv_katlar.csv`, `svm_oznitelik_gruplari.csv`, `derin_dogrulama_ozet.csv`, `final_test_3model.csv`. Grafikler 01–22.
- Sıradaki: SVM'den başlayarak ekiple adım adım öğrenme; sonra rapor ve 16 slaytlık sunum.

---

# Devam notu (17 Aralık 2026)

## Durum: bütün deneyler bitti (Aşama 0–5)

| Notebook | İçerik | Ana sonuç |
|---|---|---|
| 01 | Veri, ikiz hücre sızıntı denetimi, bölmeler | Poli hücrelerin %28,4'ünün ikizi var; rastgele bölmede poli test hücrelerinin ~%23'ü ikizini eğitimde buluyor → sızıntısız protokol B |
| 02 | Baseline + klasik modeller (LR, KNN, SVM, DT/RF, MLP) | En iyi RF: CV accuracy 0,848 (A) / 0,830 (B); recall ~0,61 |
| 03 | Dondurulmuş gömmeler (ResNet-50, DINOv2, CLIP) + LR/SVM/KNN | En iyi DINOv2 + LR: CV F1 0,810 (A) / 0,790 (B) |
| 04 | İnce ayar: sığ CNN, VGG-19, EfficientNet-B0, DINOv2; E3–E8 | En iyi DINOv2 E5 (artırma + sınıf ağırlığı): doğrulama F1 0,893; CLAHE (E8) her modelde zararlı |
| 05 | **Kilitli test (bir kez)**, öğrenme eğrisi, kararlılık + Holm, kalibrasyon, gürültü, hata analizi | Test (B, 660 hücre): DINOv2 E5 accuracy 0,916, F1 0,866 ± 0,002, recall 0,857; A'da 0,902 (Deitsch CNN %88,42) |

- Test kümesi NB05'te **bir kez** açıldı; bundan sonra hiçbir model seçimi değiştirilmeyecek.
- Bütün tablolar `results/`, grafikler `results/figures/` (01–26), koşular `results/deney_gunlugu.csv` içinde. Aşama 4 satırları NB04 notebook çıktısından alındı (F1, recall, en iyi epoch); her koşunun tam metrikleri `asama4_ozet.csv` ve `asama5_test_tum.csv` dosyalarında.
- 4 Aralık'taki sadeleştirmede çıkarılan Holm testi ve kalibrasyon (ECE/Brier), hocanın 2026 makalelerinde kullanıldığı doğrulanınca NB05'e geri eklendi. Sıcaklık ölçekleme, bilgi damıtma, Swin/ConvNeXt/SigLIP 2 kullanılmadı.
- DINOv3 HuggingFace erişimi alınamadığı için kullanılmadı.

## Kalan işler

1. **IEEE raporu** (dil, sayfa sınırı ve şablon hocadan öğrenilecek; varsayılan: Word, IEEE iki sütun, ~6 sayfa).
2. **16 slaytlık sunum** (hocanın örnek sunumunun yapısı; konuşmacı notları ve süreler).
3. **Demo notebook** (`00_sunum_demo.ipynb`, GPU'suz, birkaç dakikada; AYARLAR hücresiyle canlı değişiklik) ve **savunma rehberi** (`docs/SAVUNMA.md`: her bölüm için ne / neden / nasıl / grafik okuma, terim sözlüğü, olası sorular).
4. Ekip olarak bölüm bölüm prova.

## Kaynak notu: hocanın 2026 makaleleri (17 Aralık'ta yeniden doğrulandı)

- Küçükmanisa A., Kilimci Z. H., Duvar R., Dinçer E., "Image–Morphometric Learning for ZooScan Object Size Classification: Source-Verified Target Auditing and Fusion Reanalysis", *Biology* 15(22):2088, 2026. DOI 10.3390/biology15222088 — https://www.mdpi.com/2079-7737/15/22/2088
- Mohmand H., Kilimci Z. H., Küçükmanisa A., "Systematic Evaluation of CLIP, LLM2CLIP, and LLaVA-Enhanced CLIP for Multimodal Disaster Classification", *Sensors* 26(21), 2026. DOI 10.3390/s26217047 — AVESİS: https://avesis.kocaeli.edu.tr/yayin/64662bc9-68ec-42dd-958a-d9ae7f9015c4/systematic-evaluation-of-clip-llm2clip-and-llava-enhanced-clip-for-multimodal-disaster-classification
