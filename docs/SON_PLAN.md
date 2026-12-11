# Son plan (11 Aralık 2026): hocanın örnek projesine göre

Hocanın online derste gösterdiği örnek proje (el yazısı rakam, 16 slayt, ~9 dk) bu planın şablonu.
Ana ilkesi: **"Aynı koşullarda kontrollü karşılaştırma; yeni algoritma iddiası değil."**
Teslimler: **IEEE formatında rapor + çalıştırılabilir Python + metrikler/tahminler/grafikler + sunum.**
Her ekip üyesi bütün hattı anlatabilmeli; hoca her öğrenciye ayrı soru soracak.

## 0. Basit anlatım (ekip için özet)

Bilgisayara güneş paneli hücre fotoğrafına bakıp **"çatlak var mı, yok mu?"** dedirtmeyi öğretiyoruz. Farklı yöntemleri sırayla deneyip hangisinin daha iyi bildiğini ölçüyoruz.

**Bitenler**
1. **Hiç düşünmeyen model:** Her hücreye "sağlam" diyor. %69 tutturuyor ama hiç çatlak bulamıyor; alt çizgimiz.
2. **Elle yazılmış kurallar:** "Uzun koyu çizgi varsa çatlak." %76.
3. **Klasik makine öğrenmesi:** Fotoğraftan çizgi, doku ve koyuluk ölçümleri → KNN, SVM, Random Forest. En iyisi %85.
4. **Hazır akıllı göz:** Milyonlarca fotoğrafla önceden eğitilmiş DINOv2'nin gördükleri + basit model. %89, şimdilik en iyisi.
- **Bulgumuz:** Veri setinde neredeyse aynı "ikiz" hücreler var. Biri eğitimde, ikizi testte olursa model kopya çekmiş olur. Bunu engelleyen adil bir sınav düzeni (protokol B) kurduk.

**Sıradakiler**
5. Akıllı gözü bizim fotoğraflarla biraz daha eğitmek (ince ayar).
6. Fotoğrafları döndürüp çevirerek çoğaltmak (veri artırma).
7. Çatlaklara daha çok önem verdirmek; az oldukları için kaçırılıyorlar (sınıf ağırlığı).
8. Karar sınırını ayarlamak: model "%30 eminim" dese bile "çatlak" saymak gibi (eşik).

Her adımda tek bir şey değişiyor ve "işe yaradı mı?" diye ölçülüyor.

**En sondaki kontroller:** daha az veriyle başarı, bozuk/gürültülü fotoğrafta başarı, sonuçların tutarlılığı (şans mı?), hangi hücrelerde neden yanıldığı, ve hiç görülmemiş test fotoğraflarıyla tek seferlik final sınavı. Sonra rapor ve sunum.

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
| 05 | Final: öğrenme eğrisi, gürültü, kararlılık + Holm testi, kalibrasyon, **kilitli test bir kez**, hata analizi, final tablo | Colab GPU | ~40 dk |

Kodlar: her notebook başında tek bir **AYARLAR** hücresi (model, seed, epoch, protokol); değiştirip "Tümünü çalıştır" yeterli. Ortak kod `src/` içinde.

## 7. Sunum (16 slayt, 8–10 dk) ve rapor

0 Başlık · 1 Problem + RQ'lar · 2 Veri + EDA (ikiz bulgusu) · 3 Deney düzeni · 4 Baseline + model aileleri · 5 Müdahaleler · 6 Model karşılaştırma tablosu (CV F1 ± std, test acc, test F1, hata sayısı) · 7 Müdahalelerin etkisi · 8 Parametre duyarlılığı · 9 Öğrenme eğrileri · 10 Gürbüzlük · 11 Kararlılık · 12 Hata analizi · 13 Grup bazında hatalar · 14 Sonuç + sınırlılıklar · Yedek: kaynaklar + bireysel savunma soruları.
Her slaytta konuşmacı notu ve süre. Rapor: IEEE konferans şablonu (LaTeX, Overleaf'te açılır), aynı bölümler.

## 8. Hocanın vurgusu: sonuç değil, süreç ve anlatım

Hoca derste şunu söyledi: doğruluk düşük olabilir, önemli olan **ne yaptığınız, nasıl uyguladığınız ve nasıl anlattığınız**. Sunumda **kodu değiştirip yeniden çalıştırmamızı** isteyebilir. Bu yüzden:

1. **Canlı çalıştırılabilir sunum notebook'u (`notebooks/00_sunum_demo.ipynb`).** CPU'da, GPU'suz, **2–3 dakikada** baştan sona çalışacak. Önceden çıkarılmış öznitelikleri ve gömmeleri (repoya küçük `.npz` olarak konacak) okur. Ana tabloyu, parametre eğrilerini, karışıklık matrisini ve hata örneklerini yeniden üretir. En üstte tek bir **AYARLAR** hücresi olacak: model, k, C, γ, PCA bileşeni, ölçekleme açık/kapalı, protokol, seed, eşik, test oranı. Derin modellerin eğitimi uzun sürdüğü için onların sonuçları kaydedilmiş tahminlerden okunur; istenirse Colab'da kısa epoch'la yeniden eğitilebilir.
2. **Kod sade ve anlaşılır olacak.** Türkçe yorumlar, kısa fonksiyonlar; ekibin satır satır açıklayamayacağı teknik kullanılmayacak.
3. **Savunma rehberi (`docs/SAVUNMA.md`).** Hocanın derste saydığı her başlığa, kendi verimizle 2–3 cümlelik cevap: hangi veri, girdi/çıktı, deney tasarımı, veriyi nasıl ayırdık, test kümesi nasıl kullanıldı, metrikler ve neden, karşılaştırma yöntemleri, normalizasyon, parametre ayarı, baseline, std/sapma, accuracy/F1/precision/recall, ilk-orta-son değişiklikler, parametre değiştikçe başarı, karışıklık matrisi, öğrenme eğrileri, hata analizi. Her başlıkta ders PDF'indeki ilgili kavrama ve kodda nerede olduğuna gönderme.
4. **Canlı değişiklik provası.** Olası istekler ("k'yı 15 yap", "ölçeklemeyi kapat", "test oranını %20 yap", "seed'i değiştir", "eşiği 0,3 yap") için hangi satırın değişeceği ve sonucun ne yöne gitmesinin beklendiği.

## 9. Son kontrol (11 Aralık): bütün kaynaklarla karşılaştırma

**Not dağılımı (ders PDF'i, hafta 1–2, "Suggested assessment rubric")** ve karşılığımız:

| Ölçüt | Ağırlık | Bizde |
|---|---|---|
| Problem tanımı ve veri seti gerekçesi | %15 | RQ1–3, ELPV lisansı (CC BY-NC-SA 4.0), literatür boşluğu |
| EDA ve ön işleme | %20 | NB01: etiket dağılımı, mono/poli, ikiz denetimi; normalizasyon ve öznitelik çıkarımı |
| Baseline ve model karşılaştırması | %25 | Çoğunluk + kural tabanlı baseline; en az 3 model ailesi; aynı katlar |
| Değerlendirme ve hata analizi | %20 | CV ± std, kilitli test, karışıklık matrisi, hata görüntüleri, gruplara göre recall |
| Notebook kalitesi ve tekrar üretilebilirlik | %10 | Sabit seed, `surumler.txt`, AYARLAR hücresi, her bölümde açıklama ("notebook bir laboratuvar raporudur") |
| Sunum ve yorum | %10 | 16 slayt, konuşmacı notları, bireysel savunma |

**Ders PDF'indeki "classifier reporting checklist" (hafta 4–5):** veri sayıları ve oranlar ✓, bölme stratejisi ve sızıntı riski ✓, katın içinde ön işleme ✓, hiperparametre + seed + yazılım sürümü ✓, **her iki sınıf için** P/R/F1 (eklenecek: `classification_report`) ✓, **eşik değeri ve doğrulama ölçütü** (E6) ✓, belirsizlik: CV skorları / aralıklar ✓.

**Hocanın 2026 makaleleri (doğrulandı):** Sensors 2026 (CLIP/LLaVA; 5 seed, Holm düzeltmeli testler, bölmeler arası sızıntı bulgusu) ve Biology 2026 (hedef/etiket denetimi; seed 42/43/44; işaret-değiştirme testi + Holm; ECE/Brier/NLL; Swin-T; kapılı füzyon). İkisi de bizim ikiz hücre bulgumuzun aynısını yapıyor: **veri setindeki gizli sorunu bulup düzeltilmiş protokolle yeniden değerlendirme.** Bu yüzden NB05'e geri eklendi:
- **Eşli test + Holm düzeltmesi:** Modeller arası farkın şans olup olmadığı (3 seed × 5 kat). Hocanın örnek sunumundaki "küçük farklar üstünlük kanıtlamaz" cümlesinin sayısal karşılığı.
- **Kalibrasyon:** ECE ve Brier zaten hesaplanıyor; güvenilirlik diyagramı eklenecek.

**Düzeltilen yanlış:** `PROJE_PLANI.md` içindeki 2018 GLCM + SVM bildirisi yanlış makaleye (2022 J. Intell. Manuf.) bağlanmıştı; düzeltildi.

## 10. Takvim

| Tarih | İş | Kim |
|---|---|---|
| 11–13 Ara | NB04 yazılır → Colab'da çalıştırılır | Claude yazar, ekip çalıştırır |
| 14–16 Ara | NB05 yazılır → Colab'da çalıştırılır (test burada bir kez açılır) | Claude yazar, ekip çalıştırır |
| 17–18 Ara | Sunum demo notebook'u (CPU, 2–3 dk) + SAVUNMA.md | Claude |
| 19–21 Ara | IEEE rapor + 16 slayt + konuşmacı notları | Claude taslak, ekip düzeltir |
| 22 Ara → sunum | Bireysel savunma + canlı kod değişikliği provası | Ekip |
