# Devam notu (4 Aralık 2026, akşam)

## Durum
- **Aşama 0–2 bitti:** `notebooks/01` (veri, ikiz hücre sızıntı denetimi, bölmeler) ve `notebooks/02` (baseline + klasik modeller). En iyi klasik model Random Forest: A'da accuracy 0,848 / F1 0,715; B'de 0,830 / 0,676.
- **Aşama 3 bitti (DINOv3 hariç):** `notebooks/03_onegitimli_gommeler.ipynb`, Colab T4. Dondurulmuş gömmeler + LR / SVM / KNN, aynı bölmeler ve CV.
  - En iyisi **DINOv2 + lojistik regresyon**: A'da accuracy 0,888 / F1 0,810; B'de 0,869 / 0,790. CLIP ona çok yakın, ResNet-50 arada, el yapımı en altta.
  - A → B düşüşü yalnızca el yapımı öznitelikler ve ResNet-50'de std'den büyük; DINOv2 ve CLIP'te std'nin altında.
  - DINOv3 atlandı: HuggingFace erişim onayı bekleniyor. Onay gelince Colab Secrets'a `HF_TOKEN` eklenip notebook yeniden çalıştırılır; diğer gömmeler Drive'daki önbellekten okunur, yalnız DINOv3 hesaplanır.
- Test seti hâlâ kilitli (Aşama 7'ye kadar açılmayacak).

## Planda yapılan sadeleştirme (4 Aralık)
Ölçüt: her teknik hocanın ders slaytlarına, kendi yayınlarına (2018 GLCM+SVM, 2021 sığ CNN, 2022 gerçek zamanlı tespit, 2025 ViT) ya da veride gözlenen bir soruna dayanmalı ve ikimiz tarafından 2–3 cümleyle anlatılabilmeli.

**Çıkarıldı:** bilgi damıtma, ONNX/INT8, Holm testi, konformal tahmin, aktif öğrenme, SigLIP 2, Swin, ConvNeXt, sıcaklık ölçekleme, focal loss, label smoothing, Mixup/CutMix.

## Aşama 4 — İnce ayar (`notebooks/04_derin_ogrenme.ipynb`, Colab GPU)
| Model | Gerekçe |
|---|---|
| Sığ CNN (sıfırdan, 3–4 konv. blok) | Hocanın 2021 LCD sığ CNN çalışması; Hafta 12 |
| EfficientNet-B0 (ImageNet, ince ayar) | Transfer öğrenme (Hafta 13–14); hafif, gerçek zamanlı kullanıma uygun |
| ViT-B/16, DINOv3 ağırlıklarıyla (yoksa DINOv2 ViT-B/14) | Hocanın 2025 transformer çalışması; Aşama 3'teki dondurulmuş sonuçla doğrudan "dondurulmuş vs. ince ayar" karşılaştırması |
| (vakit kalırsa) VGG-19 | Orijinal makalenin %88,42'sini yeniden üretme |

Eğitim yalnızca eğitim kümesinde; model seçimi bölme dosyasındaki `dogrulama` alt kümesiyle. Her modelde eğitim/doğrulama kayıp ve F1 eğrileri. Geçilecek çıta: DINOv2 + LR (A'da F1 0,810, accuracy 0,888).

## Aşama 5 — İyileştirme merdiveni (en iyi 1–2 model, her seferinde tek değişiklik)
Kurallar: kararlar **B protokolünün doğrulama kümesinde** verilir; her deneme 3 seed (42, 43, 44); kazanç seed std'sinden büyük değilse "denendi, katkısı yok" yazılır; denemeler önce hızlı EfficientNet-B0'da, kazanan tarif sonra ViT'de doğrulanır.

| # | Adım | Çözdüğü sorun |
|---|---|---|
| 5.0 | Temel tarif + öğrenme oranı denemesi (1e-3 / 3e-4 / 1e-4), eğitim/doğrulama eğrileri, erken durdurma | Aşırı öğrenme (ders slayt 40) |
| 5.1 | Çözünürlük 224 → 300 | İnce mikroçatlakların küçültmede kaybolması |
| 5.2 | CLAHE açık/kapalı | EL görüntülerinde düşük kontrast (hocanın 2019 eşikleme çizgisi) |
| 5.3 | Veri artırma: 90° döndürme + çevirme → + hafif parlaklık/kontrast | Az veri; etiketi bozmayan dönüşümler (orijinal makale de 90° döndürme kullanmış) |
| 5.4 | Sınıf ağırlığı | Kusurlu sınıf azınlıkta (slayt 27, 41) |
| 5.5 | Belirsiz etiketler: 0,33 / 0,67 yumuşak hedef olarak | 401 belirsiz hücre; literatürdeki boşluk |
| 5.6 | TTA (döndürme/çevirme ortalaması) | Eğitimsiz, maliyetsiz kazanç |
| 5.7 | Ensemble: sığ CNN + EfficientNet + ViT + el yapımı RF; önce hata çakışma tablosu | Modeller farklı hücrelerde yanılıyorsa birleştirme kazandırır |
| 5.8 | Eşik: doğrulama PR eğrisinde "recall ≥ 0,90 iken en yüksek precision" | Çatlağı kaçırmak yanlış alarmdan pahalı (slayt 48, 59) |

Sunumda 3 slayt: ablation tablosu, merdiven grafiği (%88,42 çizgisiyle), PR eğrisi + seçilen eşikte karmaşıklık matrisi. Cümle kalıbı: "şunu değiştirdik → recall şu kadar arttı → bedeli precision'da şu kadar".

## Aşama 6–7 — Final
Kilitli test bir kez (A ve B). Final modeller 3 seed, ortalama ± std. Karmaşıklık matrisi, ROC/PR, hata analizi, Grad-CAM (çatlağa mı busbara mı bakıyor), mono/poli alt grupları.

## Takvim (sunum ~15. hafta)
| Tarih | İş |
|---|---|
| 4–10 Aralık | Aşama 3'e DINOv3 + Aşama 4 eğitimleri |
| 11–17 Aralık | Aşama 5 iyileştirmeleri |
| 18–24 Aralık | Kilitli test + hata analizi + Grad-CAM |
| 25 Aralık – sunum | Slaytlar + hocanın sorularına hazırlık |

## Çalışma düzeni
- Her oturuma `git pull` ile başla. Aynı notebook'u ikimiz aynı anda düzenlemiyoruz.
- Colab'dan sonuç göndermek: notebook sonundaki `GONDER = True` hücresi. Çıktılı notebook: **Dosya → GitHub'da bir kopya kaydet**, dosya yolu `notebooks/...`, "Colab'a bağlantı ekle" işaretsiz.
- Colab Secrets: `GITHUB_TOKEN` (herkes kendi token'ı), `HF_TOKEN` (DINOv3 için).
- Hocanın 2026 makaleleri doğrulandı (11 Aralık): Sensors 26(21) 2026 (CLIP/LLaVA, 5 seed, Holm, bölmeler arası tweet sızıntısı) ve Biology 15(22):2088, 2026 (hedef denetimi, seed 42/43/44, işaret-değiştirme + Holm, ECE/Brier/NLL, Swin-T, kapılı füzyon). Holm testi ve kalibrasyon bu yüzden son plana geri alındı.
