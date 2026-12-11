# Son plan (11 Aralık 2026): hocanın örnek projesine göre

Hocanın online derste gösterdiği örnek proje (el yazısı rakam, 16 slayt, ~9 dk) bu planın şablonu.
Ana ilkesi: **"Aynı koşullarda kontrollü karşılaştırma; yeni algoritma iddiası değil."**
Teslimler: **IEEE formatında rapor + çalıştırılabilir Python + metrikler/tahminler/grafikler + sunum.**
Her ekip üyesi bütün hattı anlatabilmeli; hoca her öğrenciye ayrı soru soracak.

## 1. Araştırma soruları

- **RQ1:** Sızıntısız protokolde hangi model ailesi en iyi? El yapımı öznitelik + klasik model / dondurulmuş temel model (DINOv2, CLIP) / ince ayarlı derin model.
- **RQ2:** İkiz hücre sızıntısı başarıyı yapay olarak şişiriyor mu? (Protokol A ve B)
- **RQ3:** Hangi müdahaleler kusur recall'unu artırıyor? (Veri artırma, sınıf ağırlığı, eşik)

## 2. Deney düzeni (hocanın 3. slaytı)

| Öğe | Bizde |
|---|---|
| Veri | ELPV, 2.624 EL hücresi, 300×300 gri, mono/poli; etiket = kusur olasılığı ≥ 0,5 → kusurlu (%31) |
| Ayırma | %75 eğitim / %25 kilitli test (bir kez açılacak). Eğitim içinde 5 katlı CV, seed 42, bütün modellerde aynı katlar |
| Sızıntı önlemi | Ölçekleme/PCA her katta yalnızca eğitime fit. Protokol B: aynı modülden ve ikiz hücreler aynı tarafta |
| Seçim | Ortalama CV F1 ile; test skoru hiçbir seçimde kullanılmıyor |
| Normalizasyon | Klasik: StandardScaler (pipeline içinde). Derin: [0,1] → ImageNet ortalama/std, gri → 3 kanal |
| Parametre ayarı | GridSearchCV (klasik), doğrulama kümesi + erken durdurma (derin) |
| Ana metrik | Kusurlu sınıf F1 (dengesiz veri; çatlak kaçırmak pahalı). Ayrıca accuracy, macro-F1, precision, recall, specificity, ROC/PR-AUC, hata sayısı |
| Belirsizlik | Kat std'si; 3 seed × 5 kat kutu grafiği |

## 3. Model aileleri (4. slayt)

Çoğunluk sınıfı (baseline) · Kural tabanlı (Hough + koyu alan) · LR / KNN / SVM / RF (el yapımı) · DINOv2, CLIP, ResNet-50 gömmeleri + LR/SVM · EfficientNet-B0 ve DINOv2-ViT ince ayarı.

## 4. Kontrollü müdahaleler (5 ve 7. slaytlar): her biri ebeveyninden tek fark

| # | Ebeveyn → değişiklik | Hipotez |
|---|---|---|
| E1 | El yapımı + LR → DINOv2 gömmesi + LR | Öğrenilmiş öznitelikler poli dokuyu ayırır |
| E2 | Protokol A → B (aynı model) | İkiz sızıntısı başarıyı şişirir |
| E3 | Dondurulmuş DINOv2 + LR → DINOv2 ince ayar | Ağın bu veriye uyması kazanç getirir |
| E4 | E3 + döndürme/çevirme artırması | Az veride genelleme artar |
| E5 | E4 + sınıf ağırlığı | Azınlık sınıf recall'u artar |
| E6 | E5 + doğrulamada seçilen eşik | Recall ≥ 0,90'a precision bedeliyle ulaşılır |

Başarısız müdahale de sonuçtur; olduğu gibi raporlanır (Δ yp CV F1 ve test F1).

## 5. Gösterilecek analizler (8–13. slaytlar) ve durum

| Slayt | İçerik | Durum |
|---|---|---|
| 8 Parametre duyarlılığı | KNN k eğrisi, ağaç derinliği eğitim/doğrulama, SVM C×γ ısı haritası, LR C | **Var** (NB02) |
| 9 Öğrenme eğrisi | Eğitim oranı %10–100 → doğrulama F1 (± std); derin modelde epoch eğrileri | **Yapılacak** (NB05) |
| 10 Gürbüzlük | Doğrulamaya Gauss gürültüsü + parlaklık değişimi → F1 düşüşü | **Yapılacak** (NB05) |
| 11 Kararlılık | 3 seed × 5 kat = 15 skor, kutu grafiği | **Yapılacak** (NB05) |
| 12 Hata analizi | Testte karışıklık matrisi + yanlış sınıflanan hücre görüntüleri | **Yapılacak** (NB05) |
| 13 Grup bazında hatalar | Mono/poli ve etiket olasılığına (0,33 / 0,67 / 1) göre recall; modellerin ortak hataları | Kısmen var (NB02), final modellerle yapılacak |

## 6. Notebook'lar

| NB | İçerik | Nerede | Süre |
|---|---|---|---|
| 01–03 | Veri + sızıntı, klasik modeller, dondurulmuş gömmeler | **Bitti** | — |
| 04 | İnce ayar + E3–E6 (EfficientNet-B0, DINOv2-ViT), epoch eğrileri, 3 seed | Colab GPU | ~1,5 sa |
| 05 | Final: öğrenme eğrisi, gürültü, kararlılık, **kilitli test bir kez**, hata analizi, final tablo | Colab GPU | ~40 dk |

Kodlar: her notebook başında tek bir **AYARLAR** hücresi (model, seed, epoch, protokol); değiştirip "Tümünü çalıştır" yeterli. Ortak kod `src/` içinde.

## 7. Sunum (16 slayt, 8–10 dk) ve rapor

0 Başlık · 1 Problem + RQ'lar · 2 Veri + EDA (ikiz bulgusu) · 3 Deney düzeni · 4 Baseline + model aileleri · 5 Müdahaleler · 6 Model karşılaştırma tablosu (CV F1 ± std, test acc, test F1, hata sayısı) · 7 Müdahalelerin etkisi · 8 Parametre duyarlılığı · 9 Öğrenme eğrileri · 10 Gürbüzlük · 11 Kararlılık · 12 Hata analizi · 13 Grup bazında hatalar · 14 Sonuç + sınırlılıklar · Yedek: kaynaklar + bireysel savunma soruları.
Her slaytta konuşmacı notu ve süre. Rapor: IEEE konferans şablonu (LaTeX, Overleaf'te açılır), aynı bölümler.

## 8. Takvim

| Tarih | İş | Kim |
|---|---|---|
| 11–13 Ara | NB04 yazılır → Colab'da çalıştırılır | Claude yazar, ekip çalıştırır |
| 14–16 Ara | NB05 yazılır → Colab'da çalıştırılır (test burada bir kez açılır) | Claude yazar, ekip çalıştırır |
| 17–20 Ara | IEEE rapor + 16 slayt + konuşmacı notları | Claude taslak, ekip düzeltir |
| 21 Ara → sunum | Bireysel savunma provası (soru listesi) | Ekip |
