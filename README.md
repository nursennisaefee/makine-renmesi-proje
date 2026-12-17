# Güneş Hücrelerinde Çatlak ve Kusur Tespiti (ELPV)

Makine Öğrenmesi dersi projesi — Kocaeli Üniversitesi, Doç. Dr. Ayhan Küçükmanisa.

Elektrolüminesans (EL) görüntülerinde çatlaklı ve kusurlu güneş hücrelerini tespit eden; dersteki klasik yöntemlerden (KNN, SVM, karar ağacı, MLP) önceden eğitilmiş temel modellere (DINOv2 ViT, CLIP) ve ince ayarlı derin ağlara (EfficientNet-B0, VGG-19, DINOv2) kadar adım adım ilerleyen, sızıntı denetimi yapılmış ve tekrarlanabilir bir sınıflandırma çalışması.

![Proje planı](docs/img/plan_semasi.png)

## Belgeler

- **[SON PLAN (11 Aralık) — buradan başlayın](docs/SON_PLAN.md)** — hocanın örnek projesine göre güncel plan, basit özet, not dağılımı, takvim.
- **[Proje planı ve rehber](docs/PROJE_PLANI.md)** — 9 aşamalı plan, deney merdiveni, farklılaştırıcı teknikler, literatür taraması, sunum akışı, olası sorular.

## Klasör yapısı

```
docs/        Proje planı ve görseller
src/         Ortak altyapı (ortak.py): veri, etiket şemaları, degerlendir(), deney günlüğü
notebooks/   Aşama aşama Colab notebook'ları
splits/      Dondurulmuş bölme dosyaları (protokol A ve B) — değiştirilmez
results/     Deney günlüğü, tablolar, grafikler (results/figures)
analysis/    Bağımsız analiz betikleri
```

## Notebook'lar

| Notebook | Aşama | Durum |
| --- | --- | --- |
| [00_sunum_demo](notebooks/00_sunum_demo.ipynb) (sunumda canlı) | Test görüntüsünde bütün modellerin tahmini (kayıtlı); eğitilmiş DINOv2 ile canlı tahmin, döndürülmüş haller, yüklenen görüntü | Bölüm 1–2 hazır; parametre ve eşik bölümleri eklenecek |
| [01_veri_ve_sizinti_denetimi](notebooks/01_veri_ve_sizinti_denetimi.ipynb) | 0–1: altyapı, EDA, ikiz denetimi, k-means, bölmeler | Tamam |
| [02_baseline_ve_klasik_modeller](notebooks/02_baseline_ve_klasik_modeller.ipynb) | 2: baseline, el yapımı öznitelikler, LR, KNN, SVM, RF, MLP, ablation, hata analizi | Tamam |
| [03_onegitimli_gommeler](notebooks/03_onegitimli_gommeler.ipynb) | 3: ResNet-50 / DINOv2 / CLIP gömmeleri + LR, SVM, KNN | Tamam (DINOv3 HuggingFace erişimi alınamadığı için çalıştırılmadı) |
| [04_ince_ayar](notebooks/04_ince_ayar.ipynb) (Colab, T4) | 4: sığ CNN, VGG-19 (yalnız makalenin tarifi), EfficientNet-B0, DINOv2 ViT; E3 ince ayar → E4 + artırma → E5 + sınıf ağırlığı → E6 + eşik; E7 + parlaklık/kontrast, E8 + CLAHE; 3 seed | Tamam: en iyi DINOv2 E5 (doğrulama F1 0,893, recall 0,851); CLAHE her modelde zararlı |
| [05_final_degerlendirme](notebooks/05_final_degerlendirme.ipynb) (Colab, T4 ~50 dk) | 5: öğrenme eğrisi, 3 seed × 5 kat kararlılık + Holm, **kilitli test (A ve B)**, kalibrasyon, gürültü gürbüzlüğü, hata analizi | Tamam: kilitli test (B) DINOv2 E5 accuracy 0,916, F1 0,866, recall 0,857 |

## Bölme protokolleri

| | A — literatür | B — sızıntısız |
| --- | --- | --- |
| Test | %25, etiket × tip katmanlı, rastgele (orijinal makaleyle aynı) | %25, grup bazlı (10'luk dosya blokları + ikiz hücre grupları) |
| İkizi eğitimde kalan poli test hücresi | %23,2 | %0 |

## Hızlı başlangıç

```bash
pip install -r requirements.txt
python analysis/elpv_eda_ikiz_denetimi.py
```

Betik ELPV etiket dağılımını, üç ikili etiket şemasındaki sınıf sayılarını ve poli hücrelerdeki ikiz (neredeyse aynı dokulu) hücre analizini yazdırır; ikiz gruplarını `results/ikiz_gruplari.csv` dosyasına kaydeder.

## Veri seti ve lisans

- Veri seti: [ELPV](https://github.com/zae-bayern/elpv-dataset) — 44 modülden 2.624 adet 300×300 EL hücre görüntüsü. `pip install elpv-dataset` ile yüklenir; görüntüler bu depoya eklenmez.
- ELPV görüntüleri **CC BY-NC-SA 4.0** lisanslıdır. `docs/img/ikiz_hucre_ornekleri.png` ELPV görüntülerinden türetilmiştir ve aynı lisansa tabidir.
- Atıf: Buerhop-Lutz vd. (2018), EU PVSEC; Deitsch vd. (2019), *Solar Energy* 185, 455–468; Deitsch vd. (2021), *Machine Vision and Applications* 32(4).
