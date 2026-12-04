# Güneş Paneli Çatlak Tespiti – Proje Rehberi (Doç. Dr. Küçükmanisa Formatı)

4 Aralık 2026

## Özet

Hedef: ELPV veri setinde, orijinal çalışmanın %88,42'lik doğruluğunu **aynı protokolde** geçmek (hedef: güncel en iyi ikili sonuçların %92,4–93,3 bandını aşmak) ve bunu dersteki her yöntemi deneyip güncel tekniklerle adım adım iyileştirerek göstermek.

Proje yarıyıl içi notunun tamamı, dönem notunun %70'i. Hoca görüntü işleme ve makine öğrenmesi uzmanı; sonucun yanında yöntemi, eğrileri ve her kararın gerekçesini soracak. Bu yüzden proje bir **iyileştirme merdiveni** olarak kuruluyor: baseline → dersin klasik modelleri (KNN, SVM, karar ağacı, MLP) → CNN → transfer öğrenme → güncel mimariler (ConvNeXt, Swin/ViT) → topluluk (ensemble).

Bu çizgi hocanın kendi yayınlarıyla örtüşüyor: LCD piksel hatası için GLCM+SVM (2018), eşikleme (2019), sığ CNN (2021), nesne dedektörleri (2022) ve ViT (2025).

**Bizi önceki çalışmalardan ayıran ne:** (1) ELPV'deki poli hücrelerin %28'inin neredeyse aynı bir "ikizi" olduğunu ve rastgele bölmede test hücrelerinin \~%25'inin ikizinin eğitimde kaldığını gösteren sızıntı denetimi; (2) hocanın 2026 makalelerindeki değerlendirme standardı (çoklu seed, Holm düzeltmeli testler, kalibrasyon); (3) DINOv3 ve SigLIP 2 gibi en güncel temel model öznitelikleri, derin + el yapımı füzyon ve bilgi damıtmalı gerçek zamanlı model.

**Tek cümlelik proje tanımı:** ELPV'deki 2.624 EL hücre görüntüsünde çatlaklı ve kusurlu hücreleri tespit eden; aynı protokolde literatürü geçen, sızıntı denetimi yapılmış ve tekrarlanabilir bir sınıflandırma sistemi.

## Proje planı

Plan dokuz aşamadan (0–8) oluşuyor. Her aşama bir öncekinin üstüne tek bir teknik ailesi ekliyor ve etkisini aynı bölmede ölçüyor. Böylece sunumdaki "doğruluğu adım adım nasıl artırdık" hikayesi kendiliğinden oluşuyor. Deney numaraları (#0–#23) aşağıdaki deney merdiveni ve farklılaştırıcı teknikler tablolarına karşılık geliyor; slayt numaraları Sunum akışı bölümüne.

![Proje planı: 9 aşama, 8 geçiş kriteri](img/plan_semasi.png)

Şemayı okuma: her ok bir sonraki aşamaya geçiş; yanındaki cümle o geçişin kriteri. Aşama 2–6 boyunca test seti kapalı, tüm seçimler doğrulamayla yapılıyor; test yalnızca Aşama 7'de bir kez açılıyor.

**Tüm aşamalarda değişmeyen kurallar**

- Bölme dosyaları (A ve B) bir kez üretilir, CSV olarak saklanır ve bir daha değişmez. Test seti 7. aşamaya kadar açılmaz.
- Model seçimi yalnızca eğitim içindeki doğrulamayla yapılır: klasik modellerde 5 katlı (B'de grup bazlı) çapraz doğrulama, derin modellerde eğitimin %15'i (B'de grup bazlı) doğrulama.
- Tüm modeller aynı değerlendirme kodunu kullanır; her koşu deney günlüğüne bir satır olarak yazılır: deney no, model, protokol, seed, hiperparametreler, metrikler.
- Bir teknik ancak doğrulamada iyileştirme, seed'ler arası std'den büyükse "kaldı" sayılır; aksi halde "denendi, katkısı yok" diye raporlanır. Hoca bunu da görmek ister.

### Aşama 0 – Altyapı

Amaç: Sonraki tüm karşılaştırmaların adil olması.

- [x] Colab + Drive klasör yapısı, GitHub deposu; ELPV `pip install elpv-dataset` ile yüklenir
- [x] Sabit seed'ler (42, 43, 44) ve tek bir `evaluate()` fonksiyonu: accuracy, kusurlu sınıf P/R/F1, balanced acc, ROC-AUC, PR-AUC, ECE
- [x] Deney günlüğü şablonu; Python ve kütüphane sürümleri kaydı (ders slayt 75)

Çıktı → Slayt 6 (tekrarlanabilirlik). Geçiş: aynı kod iki kez çalıştırılınca aynı sayıları veriyor.

### Aşama 1 – Veriyi tanıma ve denetim

Amaç: Veriyi anlamak ve sızıntıyı modelden önce bulmak. Projenin en farklılaştırıcı bulgusu bu aşamadan çıkıyor.

- [x] EDA: etiket dağılımı (mono/poli kırılımı), örnek görüntüler, belirsiz etiketli (0,33/0,67) hücre örnekleri, busbar problemi
- [x] İkiz hücre denetimi: doku korelasyonu, histogram, örnek çiftler; ikiz grupları dosyası
- [x] Bölme dosyaları: A (%75/%25 katmanlı, orijinal makale) ve B (10'luk blok + ikiz grupları, StratifiedGroupKFold)
- [x] Kümeleme (Hafta 10): k-means; k = 2'de kusur ağırlıklı küme kusurlu hücrelerin %56'sını topluyor (ARI 0,22), tiple ilişkisi yok (ARI ≈ 0)

Çıktı → Slayt 2–3, 6; grafik 2, 3, 16. Geçiş: bölme dosyaları donduruldu, test seti kilitlendi.

### Aşama 2 – Baseline ve dersin klasik modelleri (#0–#6)

Amaç: Derste görülen her yöntemin bu problemdeki yerini göstermek; derin öğrenmenin kazancını ölçecek zemini kurmak.

- [x] Çoğunluk sınıfı (%68,7 acc, 0 recall) ve kural tabanlı eşikleme (acc 0,756, F1 0,572)
- [x] El yapımı öznitelikler: HOG, LBP, GLCM; çatlağa özgü olanlar: Sato sırt filtresi, iskelet uzunluğu, Hough ile uzun düz çizgiler ve yönleri, busbar dışındaki koyu alan oranı (toplam 1.867 öznitelik)
- [x] Pipeline (StandardScaler + model) ile LR, KNN, SVM, karar ağacı/RF, MLP; her biri için GridSearchCV; A ve B
- [x] Parametre denemeleri görünür: KNN için k eğrisi, SVM C–gamma ısı haritası, ağaç derinliğine göre eğitim/doğrulama eğrisi (aşırı öğrenme görünüyor), LR için C; öznitelik grubu ablation'ı
- [x] SVM sonucu orijinal makalenin %82,44'üyle kıyaslandı: CV'de 0,832 (RF 0,848)

Çıktı → Slayt 7–9. Geçiş: klasik tablo tamam, en iyi klasik model belli.

### Aşama 3 – Temel model öznitelikleri: klasik ile derin arasındaki köprü (#17, #18)

Amaç: "Sınıflandırıcıdan çok öznitelik kalitesi önemli" sonucunu göstermek. Aşama 2'deki sınıflandırıcıların aynısı kullanılıyor; yalnızca girdi değişiyor. Gömmeler bir kez çıkarıldığı için ucuz.

- [ ] Donmuş gömmeler: ImageNet ResNet-50, DINOv3 (ViT ve ConvNeXt sürümleri), karşılaştırma için DINOv2 ViT-B/14, SigLIP 2 ve CLIP ViT-B/16
- [ ] Her gömme × {LR, KNN, SVM, MLP} tablosu (ısı haritası olarak); DINOv3'ün DINOv2'den gerçekten iyi olup olmadığı burada görülür, çünkü en yeni model her alanda kazanmıyor
- [ ] CLIP sıfır-örnek ("cracked solar cell" vb. metinlerle); literatürdeki %83,5 ile kıyas
- [ ] t-SNE/UMAP görselleştirmesi

Çıktı → Slayt 9–11; grafik 22. Geçiş: en iyi gömme belli (füzyon ve aktif öğrenmede kullanılacak).

### Aşama 4 – Derin öğrenme: ince ayar (#7–#13)

Amaç: Orijinal sonucu yeniden üretmek, sonra güncel omurgalarla geçmek.

- [ ] Sığ CNN (sıfırdan, Hafta 12 konusu)
- [ ] VGG-19 ile orijinal makalenin kurulumu (regresyon çıkışı, iki aşamalı eğitim, aynı augmentation) → %88,42 civarı yeniden üretilmeli
- [ ] Ortak güncel reçeteyle EfficientNet-B0, ConvNeXt-T, Swin-T: AdamW, warmup + cosine, erken durdurma, sınıf ağırlıklı kayıp, temel augmentation (çevirme, 90° döndürme, küçük afin, parlaklık/kontrast)
- [ ] Hiperparametre deneme tablosu, her model için: öğrenme oranı (ör. 1e-3 / 3e-4 / 1e-4), batch (16 / 32), dondurulan katman sayısı, weight decay, epoch ve erken durdurma; işe yaramayan denemeler de yazılır
- [ ] Her model için eğitim/doğrulama kayıp ve accuracy eğrileri; farklı öğrenme oranlarının eğrileri tek grafikte

Çıktı → Slayt 10; grafik 4. Geçiş: VGG-19 sonucu orijinale yakın (yaklaşık ±2 puan) ve en az bir güncel model onu geçiyor. Yeniden üretim tutmazsa ilerlemeden önce nedeni bulunur.

### Aşama 5 – Başarımı artırma: ablation (#10, #11, #14, #15, #19, #23)

Amaç: Doğruluğun nereden geldiğini tek tek göstermek. En iyi 1–2 model üzerinde her seferinde tek değişiklik; kalanı bir sonrakine taşınır.

- [ ] Giriş çözünürlüğü: 224 vs 300 (orijinal boyut) vs 384 — ince mikroçatlaklar küçültmede kaybolabilir
- [ ] Ön işleme: CLAHE açık/kapalı
- [ ] Augmentation şiddeti: hafif vs güçlü
- [ ] Dengesizlik: sınıf ağırlığı vs focal loss
- [ ] Etiket şeması ve belirsiz etiketler: 0,5 / sıfır / yalnız-kesin şemaları; katı / yumuşak (BCE) / regresyon (MSE)
- [ ] Label smoothing + EMA
- [ ] TTA (çevirme ve döndürme ortalaması)
- [ ] Ensemble: en iyi 3 modelin yumuşak oylaması
- [ ] Füzyon: en iyi gömme + el yapımı çatlak öznitelikleri; erken / geç / kapılı
- [ ] Eşik seçimi: doğrulamada PR eğrisi üzerinde (ör. recall ≥ 0,90 iken en yüksek precision)

Çıktı → Slayt 11–12, 14; grafik 9–11. Geçiş: final pipeline doğrulamada seçildi ve donduruldu.

### Aşama 6 – Güvenilirlik ve uygulanabilirlik (#20, #21, #22)

Amaç: "Sadece yüksek doğruluk değil, güvenilir ve kullanılabilir" demek. Hocanın 2026 makalelerindeki değerlendirme standardı ve gömülü sistem çizgisi.

- [ ] Çoklu seed: final aday modeller 3 seed × A ve B; ortalama ± std
- [ ] Anlamlılık: eşleştirilmiş testler + Holm düzeltmesi; p-değeri tablosu
- [ ] Kalibrasyon: güvenilirlik diyagramı, ECE, Brier; sıcaklık ölçekleme
- [ ] Bilgi damıtma: final model öğretmen → EfficientNet-B0/MobileNetV3 öğrenci; ONNX (+ INT8) ile CPU'da ms/görüntü, parametre, MB
- [ ] (Zaman kalırsa) Aktif öğrenme eğrisi, konformal tahmin

Çıktı → Slayt 11, 13; grafik 18–20, 23. Geçiş: final model ve öğrenci donduruldu.

### Aşama 7 – Kilitli test ve hata analizi

Amaç: Tek ve dürüst final sonuç; neden hata yaptığını anlamak.

- [ ] Test seti bir kez açılır: A ve B protokolünde final sonuçlar
- [ ] Seçilen eşikte karmaşıklık matrisi; tüm modellerin ROC ve PR eğrileri
- [ ] Yanlış negatif/pozitif galerisi + Grad-CAM (çatlağa mı busbara mı bakıyor)
- [ ] Alt gruplar: mono vs poli; belirsiz etiketli hücreler; **ikizi eğitimde olan vs olmayan test hücreleri** (sızıntının doğrudan kanıtı)
- [ ] Literatür tablosuyla karşılaştırma; ikincil görev olarak 4 sınıf sonuçları (macro-F1, karmaşıklık matrisi)

Çıktı → Slayt 13, 15–16; grafik 5–8, 13, 17.

### Aşama 8 – Sunum ve teslim

- [ ] Slaytlar Sunum akışı'na göre; her slaytın bir grafiği ve bir cümlelik mesajı olsun
- [ ] Notebook yukarıdan aşağı hatasız çalışıyor, her bloğun üstünde açıklama hücresi var
- [ ] İki grup üyesi de her slaytı anlatabiliyor
- [ ] Hocanın sorabileceği sorular en son çalışılır (dokümanın sonundaki bölüm)

**Öncelik seviyeleri** (sıkışırsanız en alttan kesin)

| Seviye | Teknikler |
| --- | --- |
| Zorunlu | İkiz denetimi ve A/B protokolü; baseline + LR/KNN/SVM/RF/MLP; DINOv3 (ve karşılaştırma için DINOv2) gömmeleri + klasik sınıflandırıcılar; VGG-19 yeniden üretimi; EfficientNet-B0, ConvNeXt-T ve Swin-T; çözünürlük, augmentation, dengesizlik, belirsiz etiket ablation'ları; ensemble + eşik; 3 seed + anlamlılık testi; kalibrasyon; hata analizi ve Grad-CAM |
| Güçlü tavsiye | CLIP (sıfır-örnek + donmuş); 4 sınıflı şiddet sınıflandırması (macro-F1); derin + el yapımı füzyon; bilgi damıtma + CPU gecikme ölçümü; k-means kümeleme |
| Zaman kalırsa | Aktif öğrenme eğrisi; konformal tahmin; YOLO ile PVEL-AD lokalizasyonu |

**İş bölümü (iki kişi):** Kişi 1 — veri, denetim, klasik ML, temel model gömmeleri, istatistik ve kalibrasyon. Kişi 2 — derin modeller, ablation, ensemble, bilgi damıtma, Grad-CAM. Hata analizi ve sunum ortak.

**Hesap bütçesi:** Colab T4 ile dört derin model × 3 seed × 2 protokol ≈ 24 eğitim. Checkpoint ve gömmeleri Drive'a kaydedin; oturum kopunca baştan başlamayın. Klasik modeller ve gömme probları GPU olmadan da koşar.

## Hocanın araştırma çizgisi

Doç. Dr. Ayhan Küçükmanisa'nın 31 dergi makalesi ve 35 bildirisi var ([AVESİS](https://avesis.kocaeli.edu.tr/ayhan.kucukmanisa/publications)). Güneş paneli (PV) üzerine yayını yok, ama projemize doğrudan benzeyen dört hat var: endüstriyel kusur tespiti, çatlak tespiti, gerçek zamanlı/gömülü sistemler ve son dönemde transformer modelleri.

| Yıl | Çalışma | Teknik | Projemiz için anlamı |
| --- | --- | --- | --- |
| 2018 | [LCD piksel hatası – GLCM + SVM](https://link.springer.com/article/10.1007/s10845-020-01704-9) (IMASCON) | Elle tasarlanmış doku öznitelikleri + SVM | Klasik ML baseline'ımız bunun aynısı olmalı |
| 2018 | Gömülü platformda derin öğrenme ile yol çatlağı tespiti (ICCVIP) | CNN, gömülü cihaz | Hoca çatlak problemini biliyor; hız/FPS sorabilir |
| 2019 | LCD TV piksel hatası – uyarlamalı eşikleme (SIU) | Klasik görüntü işleme | Ön işleme basamağı olarak göstermeli |
| 2021 | [LCD piksel hatası – sığ CNN](https://avesis.kocaeli.edu.tr/yayin/17def84e-b069-42dc-8f34-1d39b88ab738/lcd-pixel-defect-detection-using-shallow-cnn-based-approach) (INISTA) | Sıfırdan küçük CNN | Kendi CNN'imiz = bu basamak |
| 2022 | [LCD için gerçek zamanlı hatalı piksel tespiti](https://avesis.kocaeli.edu.tr/yayin/024b5640-8db0-490b-accf-9c170d1a44a4/a-real-time-defective-pixel-detection-system-for-lcds-using-deep-learning-based-object-detectors) (J. Intelligent Manufacturing) | Derin öğrenme nesne dedektörleri karşılaştırması | YOLO ile lokalizasyon basamağı |
| 2025 | [EKG görüntülerinden ViT ile kalp hastalığı](https://arxiv.org/abs/2310.12630v1) (Image and Vision Computing) | Google-ViT, BEiT, Swin; 5-katlı CV | En güncel basamak: ViT/Swin karşılaştırması |
| 2025 | Gömülü cihazlarda gerçek zamanlı demiryolu bakım denetimi (ESAI'25) | Gömülü, gerçek zamanlı | Çıkarım süresi raporlamalıyız |
| 2024 | Az örnekle öğrenme için ProtoNet + öz-bilgi damıtma (IEEE Access) | Few-shot | Az örnekli çatlak sınıfı için konuşulabilir |

**Hocanın makalelerinden çıkan biçim kalıbı** (EKG–ViT makalesi örnek alındı):

- Bölüm sırası: Giriş → İlgili Çalışmalar → Önerilen Çerçeve (veri, ön işleme, modeller) → Deneysel Sonuçlar → Sonuç.
- Bir **blok diyagram** ile tüm akış ve ön işleme adımlarının görselleri veriliyor.
- Hiperparametreler model başına bir tabloda: epoch, batch, öğrenme oranı, warmup, optimizer (AdamW); grid search ile seçildiği yazılıyor.
- 5-katlı çapraz doğrulama + ayrıca tek bir 80/20 holdout sonucu.
- Metrikler: accuracy, precision, recall, F1; ayrıca eğitim/doğrulama kayıp eğrileri ile aşırı öğrenme olmadığı gösteriliyor.
- Literatür karşılaştırma tablosu: aynı veri setindeki önceki çalışmalarla.

O makalede karmaşıklık matrisi yoktu; ama ders notlarında zorunlu olduğu için bizde kesinlikle olacak (aşağıda).

## Ders notlarından zorunlu kurallar

Hocanın Hafta 1–5 slaytları puanlamayı ve raporlama biçimini açıkça tanımlıyor; sunum bu listeye göre kurulmalı.

**Ders izlencesi ve not dağılımı**

Proje yarıyıl içi notunun %100'ü; yarıyıl içi dönem notunun %70'i, final %30'u. Proje sunumu 15. haftada. İzlencedeki model konuları projede birebir kullanılacak:

| Hafta | Konu | Projede karşılığı |
| --- | --- | --- |
| 4–5 | Denetimli öğrenme, sınıflandırma, lojistik regresyon | Baseline ve ilk öğrenen model |
| 6 | En yakın komşu (KNN) | El yapımı öznitelikler + KNN |
| 7 | Destek vektör makineleri | Öznitelik + SVM (orijinal ELPV makalesinin yöntemi) |
| 9 | Karar ağaçları | Karar ağacı ve Random Forest |
| 10 | Kümeleme | EDA: etiketsiz k-means kümelerinin kusur etiketiyle uyumu |
| 11 | Yapay sinir ağları | Öznitelikler üzerinde MLP |
| 12 | Konvolüsyonel sinir ağları | Sıfırdan sığ CNN |
| 13–14 | Derin öğrenme | Transfer öğrenme, ConvNeXt, Swin/ViT, ensemble |

**Hocanın sözlü istediği sunum iskeleti (ders notu)**

1. Projenin amacı.
2. Veri seti: kendimiz mi oluşturduk, hazır mı kullandık? (Bizde: hazır, ELPV.) Veri seti olmayan projeye girilmemeli.
3. Konuyla ilgili daha önce yapılanlar ve **boşlukları**.
4. Ne uyguladık, hangi parametreleri denedik, neyi değiştirdik, nasıl iyileştirdik: **detaylı**.

Hoca dönem içinde "nereye geldiniz" diye soracak. Her aşamada gösterilebilecek bir çıktı (EDA grafikleri, baseline tablosu, model karşılaştırması) hazır tutulmalı. Görev denetimli öğrenme: ELPV etiketli.

Aşağıdaki rubrik ve kontrol listesi hocanın Hafta 1–5 slaytlarından; rubrik slaytta "önerilen" olarak geçiyor ama sunumun kapsamını gösteriyor.

**Puanlama rubriği (Hafta 1–2, slayt 69)**

| Kalem | Ağırlık | Bizde karşılığı |
| --- | --- | --- |
| Baseline ve model karşılaştırması | %25 | Deney merdiveni tablosu (en az 3 model) |
| EDA ve ön işleme | %20 | Sınıf dağılımı, örnek görüntüler, ön işleme adımları |
| Değerlendirme ve hata analizi | %20 | Karmaşıklık matrisi, ROC/PR, yanlış sınıflanan görüntüler |
| Problem tanımı ve veri seti gerekçesi | %15 | Görev tipi, hedef, veri kartı, lisans |
| Notebook kalitesi ve tekrarlanabilirlik | %10 | Seed, sabit bölme, yukarıdan aşağı çalışan notebook |
| Sunum ve yorumlama | %10 | Her kararın "neden"i |

**Kilometre taşları (slayt 66):** H2 fikir/veri/metrik → H4 veri temizleme + EDA → H6 baseline → H8 en az üç model karşılaştırması → H10 ayar + hata analizi → H12 final sunum + notebook. Hoca "son dakika yapay zekâ ile üretilmiş projeleri" yakalamak için ara kanıt istiyor; her aşamanın çıktısını saklayın.

**Raporlama kontrol listesi (Hafta 4–5, slayt 75) – sunumda birebir olmalı:**

- [ ] Veri: N, sınıf sayıları, pozitif oranı (prevalans)
- [ ] Bölme: rastgele / grup / zaman stratejisi ve sızıntı riski
- [ ] Ön işleme: yalnızca eğitim katlarında fit edildiği
- [ ] Model: hiperparametreler, seed, yazılım sürümleri
- [ ] Metrikler: sınıf başına P/R/F1, ROC/PR eğrileri
- [ ] Eşik: seçilen değer ve doğrulama setinde hangi kriterle seçildiği
- [ ] Belirsizlik: CV skorlarının ortalaması ± std
- [ ] En az bir hata analizi slaytı (slayt 50: "Final projects should include at least one error-analysis slide")

**Hocanın özellikle üstüne bastığı tuzaklar**

- "%95 doğruluk" tuzağı: kusurlu sınıf azınlıktaysa her şeye "sağlam" diyen model de yüksek accuracy alır. Bunu sunumda kendimiz gösterelim.
- Test setiyle ayar yapmak = sızıntı. Eşik ve hiperparametre doğrulama setinde seçilir, test bir kez kullanılır.
- Görüntü veri setlerinde yakın kopyalar bölmeler arasına düşmemeli; "yeni olacak birim" bazında bölünmeli (slayt 35). Bizim için o birim **panel modülü**; ELPV modül numarası vermediği için ardışık dosya blokları ve ikiz hücre grupları birlikte grup olarak kullanılıyor (protokol B).
- Ölçekleme/normalizasyon tüm veriye değil sadece eğitime fit edilir; pipeline kullanılır.
- "Çok iyi" sonuç sızıntı denetimi ister (slayt 37).

## Problem tanımı ve veri seti

Veri seti: [ELPV](https://github.com/zae-bayern/elpv-dataset), 44 modülden 2.624 adet 300×300, 8-bit gri seviye EL hücre görüntüsü; görüntüler CC BY-NC-SA 4.0 lisanslı. Ana görev, literatürle kıyaslanabilmek için **ikili sınıflandırma**: kusurlu (1) / sağlam (0). Pozitif sınıf kusurlu.

**Kendi EDA'mız (labels.csv, 4 Aralık 2026)**

| Kusur olasılığı | Mono | Poli | Toplam |
| --- | --- | --- | --- |
| 0 (sağlam) | 588 | 920 | 1.508 |
| 0,33 | 117 | 178 | 295 |
| 0,67 | 56 | 50 | 106 |
| 1 (kusurlu) | 313 | 402 | 715 |
| Toplam | 1.074 | 1.550 | 2.624 |

- Etiketler sürekli değil, dört değerli (0, 1/3, 2/3, 1). 0,5 eşiğiyle ikiliye çevrildiğinde 821 kusurlu hücre var (%31,3); veri dengesiz. Bu durumda "her şeye sağlam" diyen baseline %68,7 accuracy alır.
- Ara değerler (0,33 ve 0,67; toplam 401 hücre) uzmanların emin olmadığı hücreler. Bunların nasıl kullanılacağı bir tasarım kararı ve literatürdeki boşluklardan biri (aşağıda).
- **Hücre–modül eşleşmesi verilmiyor.** `load_dataset()` yalnızca görüntü, olasılık ve tip döndürüyor. Ancak dosyalar sıralı: mono/poli tipi 10 ardışık blok halinde değişiyor (60, 300, 180, 360, 714, 530, 72, 180, 48, 180 hücre). Bu, hücrelerin modül sırasıyla dizildiğini düşündürüyor; görsel olarak doğrulanmalı.

**Sızıntı denetimi: ikiz hücreler (ön analiz, 4 Aralık 2026)**

Poli kristal hücrelerde tane dokusu her wafer'a özgü olduğu için, busbar ve parmak çizgilerini (satır/sütun ortalamalarını) çıkarıp kalan dokunun korelasyonunu tüm poli çiftler arasında hesapladık. Dağılım iki tepeli çıktı ve görsel kontrol, yüksek korelasyonlu çiftlerin neredeyse aynı görüntü olduğunu doğruladı. Bunlar büyük ihtimalle aynı külçeden ardışık kesilmiş kardeş wafer'lar.

| Bulgu (korelasyon ≥ 0,9) | Değer |
| --- | --- |
| İkizi olan poli hücre | 440 / 1.550 (%28,4), 147 grup |
| İkiz çifti sayısı | 572 (257'si 1–3 dosya arayla, 47'si tam 542 dosya arayla) |
| İkizlerin aynı ikili etiketi taşıma oranı | %88,6 |
| Orijinal makaledeki gibi rastgele %75/%25 bölmede, ikizi eğitimde kalan poli test hücresi | %25,5 (20 tekrar, std 2,2); dondurulmuş A bölmesinde %23,2, B'de %0 |
| 60'lık ardışık blokların ayıramadığı ikiz çiftleri | %32,0 |

![İkiz hücre örnekleri (ilk 4 satır ikiz çiftler, son satır rastgele çift)](img/ikiz_hucre_ornekleri.png)

Yani literatür protokolünde poli test hücrelerinin dörtte biri için model, eğitimde neredeyse aynı görüntüyü zaten görmüş oluyor. Mono hücrelerde doku düz olduğu için bu yöntemle ikiz tespit edilemiyor. Eşik (0,9) sezgisel; sunumdan önce örnek çiftler görsel olarak kontrol edilmeli ve analiz notebook'a konmalı.

**İki değerlendirme protokolü**

| Protokol | Nasıl | Neden |
| --- | --- | --- |
| A – Literatür protokolü | %75 eğitim / %25 test, etiket ve tipe göre katmanlı; orijinal makaleyle aynı | %88,42 ile birebir kıyaslama |
| B – İkiz-farkında grup protokolü | Gruplar = 10'luk ardışık dosya blokları ile ikiz gruplarının birleşimi (200 grup, en büyüğü %8,4); StratifiedGroupKFold. 60'lık bloklar denendi ama ikizlerle birleşince verinin %25'i tek gruba düşüyor | İkizlerin ve aynı modülün hücrelerinin iki tarafa düşmesini engellemek |

A ile B arasındaki fark, literatürdeki skorların ne kadarının sızıntıdan geldiğinin ölçüsü olur. Bu, hocanın sızıntı slaytlarının (35, 37, 57) ve kendi 2026 çalışmalarındaki bölme denetimlerinin doğrudan uygulaması.

**Hocanın şablonuna göre proje öneri kartı (slayt 68)**

| Başlık | Cevap |
| --- | --- |
| Görev tipi | İkili sınıflandırma (ana); ek: 4 sınıflı şiddet |
| Hedef y | Hücre kusurlu mu (olasılık ≥ 0,5) |
| Girdi X | 300×300 gri EL görüntüsü; klasik modellerde ondan çıkarılan öznitelikler |
| Metrikler | Accuracy (literatürle kıyas için) + kusurlu sınıf recall/precision/F1, balanced accuracy, ROC-AUC, PR-AUC |
| Baseline | Çoğunluk sınıfı: %68,7 accuracy, 0 recall |
| Riskler | Dengesizlik, belirsiz etiketler, mono/poli doku farkı, busbar çizgilerinin çatlağa benzemesi, modül bilgisinin olmaması |

Ek veri setleri (opsiyonel): lokalizasyon için [PVEL-AD](https://github.com/binyisu/PVEL-AD), piksel düzeyi çatlak maskesi için [LBNL benchmark](https://www.osti.gov/biblio/1871275).

## Literatür, boşluklar ve hedef çıta

Önceki çalışmalar ELPV'yi en az yedi farklı şekilde etiketlemiş; bu yüzden yayınlardaki doğruluk değerleri doğrudan karşılaştırılamaz. Geçmemiz gereken kesin referans orijinal makalenin **%88,42**'si; güncel en iyi ikili sonuçlar **%92,4–93,3** bandında. %95–98 raporlayan çalışmalar rastgele ya da tarif edilmemiş bölme kullanıyor.

**ELPV'yi nasıl sınıflandırmışlar** (sınıf sayıları bizim labels.csv sayımımız)

| Etiket şeması | Eşleme | Sınıf sayıları | Kullananlar |
| --- | --- | --- | --- |
| İkili, 0,5 eşiği | 0 ve 0,33 → sağlam; 0,67 ve 1 → kusurlu | 1.803 / 821 (%31 kusurlu) | Deitsch 2019 (karmaşıklık matrisleri), [Fault-level grading 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC9928505/), [Applied Sciences 2026](https://www.mdpi.com/2076-3417/16/4/2148) (yazılı eşik) |
| İkili, sıfır eşiği | 0 → sağlam; > 0 → kusurlu | 1.508 / 1.116 (%43 kusurlu) | [Electronics 2026](https://www.mdpi.com/2079-9292/15/17/3915), [arXiv 2208.05994](https://arxiv.org/pdf/2208.05994), [arXiv 2106.10962](https://arxiv.org/pdf/2106.10962) |
| İkili, yalnız kesin etiketler | 0 vs 1; 0,33 ve 0,67 dışlanır | 1.508 / 715 (2.223 hücre) | Fault-level grading 2023 |
| 4 sınıf şiddet | 0 / 0,33 / 0,67 / 1 | 1.508 / 295 / 106 / 715 | [Al-Waisy 2022](https://peerj.com/articles/cs-992), [Song 2024](https://arxiv.org/html/2408.06229v1), [Demir 2025](https://doaj.org/article/dcd34e5b40e449dcbbccb20c87fb3e7a), [Gündoğdu ve Çalışan 2026](https://dergipark.org.tr/en/pub/adyumbd/article/1989408) |
| Regresyon | Olasılık hedefi (MSE), sonra 4 sınıfa yuvarlama | — | [Deitsch 2019](https://ar5iv.arxiv.org/html/1807.02894) |
| Yeniden etiketleme | Ara olasılıklar k-means ile yeniden atanıyor | — | [ResNet-101 + RegNetX füzyonu, 2026](https://www.sciencedirect.com/science/article/pii/S246822762600493X) (tam metne erişemedik) |
| Kusur tipi (çatlak, kırık, parmak kopukluğu…) | ELPV'de yok, başka veri setleri | — | [PVEL-AD](https://github.com/binyisu/PVEL-AD) (12 sınıf, kutu), [UCF EL Defect](https://github.com/ucf-photovoltaics/UCF-EL-Defect) (segmentasyon), [LBNL çatlak maskeleri](https://www.osti.gov/biblio/1871275), [Sensors 2026](https://www.mdpi.com/1424-8220/26/12/3775) (özel 20 bin görüntü) |

**ELPV sonuçları, yeniden eskiye**

| Yıl | Çalışma | Şema | Yöntem | Bölme | Sonuç |
| --- | --- | --- | --- | --- | --- |
| 2026 | [Gündoğdu ve Çalışan, Adıyaman Üniv. Müh. Bil. Derg.](https://dergipark.org.tr/en/pub/adyumbd/article/1989408) | 4 sınıf | SE-ResNet50; ResNet50, MobileNetV2, EfficientNetB0 | Katmanlı 5 katlı CV | Acc %76,09, macro-F1 0,559 |
| 2026 | [Electronics 15(17) 3915](https://www.mdpi.com/2079-9292/15/17/3915) | İkili, sıfır eşiği | LBP + Gabor + dalgacık, AdaBoost seçimi; Raspberry Pi 5 | 5 katlı CV + iç içe CV | Acc %79,00 (iç içe %77,55); EfficientNetV2-B0 %83,16; \~37 ms/görüntü |
| 2026 | [Applied Sciences 16(4) 2148](https://www.mdpi.com/2076-3417/16/4/2148) | İkili, "≥ 0,5" | CLAHE tabanlı kusur-farkında RGB; ResNet-50, EfficientNet-B0/B3; focal loss + eşik ayarı | Katmanlı eğitim/doğrulama/test | Acc %92,39 |
| 2025 | [Demir, IEEE Access](https://doaj.org/article/dcd34e5b40e449dcbbccb20c87fb3e7a) | İkili ve 4 sınıf | Sıfırdan CNN öznitelikleri + RSWS | Tarif edilmemiş | %98,17 / %97,02 |
| 2024 | [Song vd., arXiv 2408.06229](https://arxiv.org/html/2408.06229v1) | 4 sınıf, mono ve poli ayrı | VGG-16 öznitelik + LR/SVM/RF; VGG-19, ResNet-50 | Tip içinde katmanlı %80/%20, 50 tekrar | VGG-19: mono %86,45, poli %87,75 |
| 2023 | [NAS + bilgi damıtma, arXiv 2302.07455](https://arxiv.org/pdf/2302.07455) | İkili | Hafif ağ, mimari arama, KD | — | Acc %93,28, F1 %90,11 |
| 2023 | [Fault-level grading](https://pmc.ncbi.nlm.nih.gov/articles/PMC9928505/) | 0 vs 1; 0,5 eşiği; 4 sınıf | GLCM/LBP + YSA; özel CNN | Rastgele %70/15/15 | CNN: 4 sınıf %83,5; 0,5 eşiği %89,3 (metin) / %84,3 (tablo) |
| 2022 | [Al-Waisy vd., PeerJ CS](https://peerj.com/articles/cs-992) | İkili ve 4 sınıf | Inception-V3 + ResNet50 füzyonu | Rastgele %80/%20 | %98,15 / %95,35 |
| — | Akram vd. ([LBNL derlemesinde](https://escholarship.org/content/qt2mt97497/qt2mt97497.pdf?t=rrmbcm)) | İkili | Hafif CNN + veri artırma | — | Acc %93,02 |
| — | [Lumi-Transformer (UNSW)](https://huggingface.co/UNSW-MasterAI/Lumi-Transformer) | İkili | Transformer | — | Acc %91,7 |
| — | [Çok modlu LLM, sıfır-örnek](https://escholarship.org/content/qt4jz940jk/qt4jz940jk.pdf) | İkili | Eğitimsiz LLM/CLIP | — | Acc %83,5 |
| 2019 | [Deitsch vd., Solar Energy](https://ar5iv.arxiv.org/html/1807.02894) | Regresyon → ikili raporlama | VGG-19 ince ayar; KAZE/VGG + SVM | %75/%25 katmanlı | CNN %88,42 (F1 %88,38); SVM %82,44 |

**Literatürdeki tutarsızlıklar** (hocanın ZooScan makalesindeki "hedef denetimi"nin bu veri setindeki karşılığı; bir slayt olabilir)

- Bazı makaleler sağlam/kusurlu sayılarını ters veriyor: 1.116 sağlam, 1.508 kusurlu. Doğrusu, olasılığı 0 olan 1.508 hücre.
- Applied Sciences 2026 "≥ 0,5" eşiğini yazıyor ama verdiği 1.909 / 715 sayıları yalnızca olasılığı 1 olanları kusurlu saymaya karşılık geliyor; ≥ 0,5 ile 821 kusurlu hücre çıkmalı.
- Görüntü ve modül sayıları farklı yazılıyor: 2.426 görüntü ([Springer 2026](https://link.springer.com/article/10.1007/s44443-026-00566-0)), 42 panel (arXiv 2106.10962). Doğrusu 2.624 görüntü, 44 modül.
- Fault-level grading makalesinde metin ve tablo sonuçları birbirini tutmuyor; Al-Waisy'nin 4 sınıf sayıları orijinal dağılımla uyuşmuyor.

**Güncel eğilimler (2025–2026)**

- Titiz değerlendirme kullanan yeni çalışmalar daha düşük ama gerçekçi sayılar veriyor: 4 sınıfta macro-F1 0,559 (Adıyaman 2026), el yapımı özniteliklerle iç içe CV'de %77,55 (Electronics 2026). Ara sınıflar (0,33 ve 0,67) tüm modellerin zorlandığı yer (Song 2024).
- 2026'nın en kapsamlı EL karşılaştırmasında ([Sensors 2026](https://www.mdpi.com/1424-8220/26/12/3775), başka veri seti) ConvNeXt-T en iyi; ViT ve Swin-T yakın; eşleştirilmiş Wilcoxon + Holm kullanılmış. Yazarlar modül bazında bölme yapamadıklarını sınırlama olarak yazıp gelecek iş olarak öneriyor; bizim B protokolümüz tam olarak bunu yapıyor.
- Teknik eğilimler: CLAHE tabanlı girdi gösterimi, focal loss + eşik ayarı, çözünürlük verimliliği, belirsiz etiketlerin yeniden düzenlenmesi, kenar cihazda çalıştırma.

**Bizim tercihimiz**

- **Ana görev:** İkili, 0,5 eşiği. Orijinal makaleyle karşılaştırmayı sağlar ve en sık yazılan eşik bu. Accuracy (literatürle kıyas için) + kusurlu sınıf recall/F1.
- **İkincil görev:** 4 sınıf şiddet, macro-F1 ile; Song 2024 ve Adıyaman 2026 ile kıyas.
- **Etiket şeması duyarlılığı:** Aynı model 0,5 / sıfır / yalnız-kesin şemalarında; literatür sayılarının neden karşılaştırılamadığını gösterir.
- **Çatlak:** ELPV etiketi çatlağı da kapsayan genel bir kusur etiketi. Proje adı "çatlak ve kusur tespiti" olmalı; çatlağın yeri Grad-CAM ile gösterilir, istenirse LBNL maskeleriyle çatlak segmentasyonu eklenir.

**Orijinal makaleden kopyalanacak kurulum ayrıntıları** (protokol A için): 1.968 eğitim / 656 test; iki aşamalı ince ayar (önce sadece yeni katmanlar Adam lr 1e-3, sonra tüm ağ SGD lr 5e-4, momentum 0,9); batch 16, en çok 100 epoch; artırma: %2 ölçek, ±3° döndürme, %2 kaydırma, yatay/dikey çevirme, 90° döndürme.

**Projenin dolduracağı boşluklar** (hocanın "boşluklarını" sorusu için)

1. **Sızıntı ve ikiz hücreler:** Taranan ELPV çalışmaları rastgele ya da tarif edilmemiş bölme kullanıyor; poli hücrelerdeki ikiz wafer sorunu bulabildiğimiz hiçbir çalışmada raporlanmamış. Biz ikiz denetimini yapıp hem A hem B protokolünü raporluyoruz.
2. **Tek bölme, tek seed:** Çalışmaların çoğu tek bölme kullanıyor; tekrarlı bölme kullananlar var (Song 2024, Electronics 2026, Adıyaman 2026) ama ELPV'de anlamlılık testi kullanan bir çalışmaya rastlamadık. Biz çoklu seed, ortalama ± std ve Holm düzeltmeli eşleştirilmiş testler kullanıyoruz.
3. **Kalibrasyon:** Model olasılıklarının ne kadar güvenilir olduğu (ECE, Brier) ELPV'de bulabildiğimiz çalışmalarda ölçülmemiş.
4. **Belirsiz etiketler:** Orijinal makale olasılığı regresyonla (MSE) öğrenmiş; sonraki çalışmalar farklı eşlemeler kullanıyor. Katı etiket, yumuşak etiket, regresyon ve belirsizleri dışlama seçeneklerini aynı protokolde karşılaştırıyoruz.
5. **Temel modeller:** ELPV'de CLIP yalnızca sıfır-örnekle denenmiş (%83,5); DINOv2/DINOv3 gibi öz-denetimli temel modellerin donmuş öznitelikleri ile ince ayarın karşılaştırmasına rastlamadık.
6. **Klasikten güncele tek tablo ve alt grup analizi:** KNN'den Swin'e kadar tüm yöntemler aynı bölmede; mono/poli ayrı raporlama; Grad-CAM ile modelin çatlağa mı busbara mı baktığı.

## Deney merdiveni

Sunumun omurgası bu tablo: her satır bir öncekine göre tek bir şeyi değiştiriyor (slayt 42) ve sırası dersin izlencesini izliyor. "Parametreler" sütunu, hocanın defter notundaki "parametreleri denedim/değiştirdim" kısmının kanıtı; her biri doğrulama katlarında aranır. Sonuç sütunlarını deneyleri koştukça doldurun (A = literatür protokolü, B = sıkı blok protokolü).

| # | Model | Öncekine göre değişen | Aranacak parametreler | Acc (A) | F1 kusurlu (A) | Recall kusurlu (A) | F1 kusurlu (B) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Çoğunluk sınıfı | — | — | 0,687 | 0 | 0 | 0 |
| 1 | Kural: Hough ile uzun düz koyu çizgi + koyu alan eşiği | Öğrenme yok | t1, t2 (20 × 20 aday) | 0,756 | 0,572 | 0,523 | 0,590 |
| 2 | El yapımı öznitelikler (HOG, LBP, GLCM, çatlak, koyu alan, yoğunluk) + lojistik regresyon | İlk öğrenen model | C, sınıf ağırlığı | 0,807 | 0,700 | 0,716 | 0,670 |
| 3 | Aynı öznitelikler + KNN | Mesafe tabanlı model | k, ağırlık, PCA boyutu | 0,799 | 0,623 | 0,531 | 0,526 |
| 4 | Aynı öznitelikler + SVM (RBF) | Doğrusal olmayan sınır | C, gamma, sınıf ağırlığı | 0,832 | 0,712 | 0,662 | 0,650 |
| 5 | Karar ağacı → Random Forest | Ağaç / topluluk | derinlik, yaprak boyu, sınıf ağırlığı | 0,764 → **0,848** | 0,676 → **0,715** | 0,784 → 0,612 | 0,658 → **0,676** |
| 6 | MLP (öznitelikler üzerinde) | İlk yapay sinir ağı | Gizli katman, alpha | 0,825 | 0,692 | 0,625 | 0,652 |
| 7 | Sığ CNN (sıfırdan, 3–4 konv. blok) | Elle öznitelik → öğrenilen öznitelik | Filtre sayısı, dropout, lr, batch |  |  |  |  |
| 8 | VGG-19 ince ayar (orijinal makalenin tekrarı) | Transfer öğrenme | Makaledeki ayarlar | (≈ %88,4 beklenir) |  |  |  |
| 9 | EfficientNet-B0 / ResNet-50 iki aşamalı ince ayar | Daha modern omurga | lr, dondurulan katman sayısı, giriş boyutu |  |  |  |  |
| 10 | #9 + güçlü augmentation + sınıf ağırlığı/focal loss | Dengesizlik ve genelleme | Augmentation şiddeti, focal gamma |  |  |  |  |
| 11 | #10 + yumuşak etiket (0,33/0,67 hedefleri) | Belirsiz etiket boşluğu | Katı vs yumuşak etiket |  |  |  |  |
| 12 | ConvNeXt-Tiny / EfficientNetV2-S | Güncel CNN | lr, AdamW weight decay, cosine plan |  |  |  |  |
| 13 | Swin-Tiny / ViT-B/16 / BEiT ince ayar | CNN → transformer (hocanın 2025 makalesindeki aile) | lr, warmup oranı, epoch |  |  |  |  |
| 14 | En iyi 3 modelin yumuşak oylaması + TTA (çevirme/döndürme) | Ensemble | Model seçimi, ağırlıklar |  |  |  |  |
| 15 | #14 + doğrulamada seçilmiş eşik | Eşik ayarı (0,5 yerine) | Recall hedefine göre eşik |  |  |  |  |
| 16 (ops.) | YOLO11n, PVEL-AD | Sınıflandırma → lokalizasyon (hocanın 2022 makalesi) | img boyutu, epoch; mAP@0.5, FPS |  |  |  |  |

\#0–#6 değerleri Notebook 02'den: eğitim kümesinde 5 katlı CV ortalaması, eşik 0,5; test seti kullanılmadı. En iyi klasik model Random Forest; recall tüm klasik modellerde \~0,6–0,7'de takılıyor ve A → B düşüşü en büyük KNN'de (ikiz hücrelerin model düzeyindeki kanıtı).

\#8 satırı önemli: orijinal sonucu kendi kodumuzla yeniden üretmek, sonraki iyileştirmelerin gerçek olduğunu kanıtlar. Final model test setinde **yalnızca bir kez** çalıştırılır. GPU gerektiğinden #7 ve sonrası Google Colab'da, #1–#6 dizüstü bilgisayarda koşabilir.

## Farklılaştırıcı teknikler (hocanın araştırma alanından)

Projeyi önceki ELPV çalışmalarından ayıracak dokuz teknik seçildi; her biri hocanın kendi yayınlarında kullandığı bir yöntemin bu probleme uygulanması. Hocanın 2026 makaleleri güncel modelleri (Swin-T, CLIP) titiz bir değerlendirmeyle birleştiriyor: etiket/bölme denetimi, çoklu seed, Holm düzeltmeli testler, kalibrasyon. Bu yüzden ilk üç madde "zorunlu".

| Öncelik | Teknik | Hocanın ilgili çalışması | ELPV literatüründe | Ne gösterir |
| --- | --- | --- | --- | --- |
| 1 – Zorunlu | İkiz hücre / sızıntı ve etiket denetimi; A vs B protokolü | [ZooScan hedef denetimi (Biology 2026)](https://www.mdpi.com/2079-7737/15/22/2088); [CrisisMMD'de bölmeler arası ortak tweet tespiti (Sensors 2026)](https://avesis.kocaeli.edu.tr/yayin/64662bc9-68ec-42dd-958a-d9ae7f9015c4/systematic-evaluation-of-clip-llm2clip-and-llava-enhanced-clip-for-multimodal-disaster-classification) | Rastlamadık | Literatür skorlarının ne kadarı sızıntıdan geliyor |
| 2 – Zorunlu | Çoklu seed (en az 3), ortalama ± std, fold bazında eşleştirilmiş test + Holm düzeltmesi; test setinde McNemar | Sensors 2026 (5 seed, Holm); Biology 2026 (seed 42/43/44, işaret-değiştirme testi + Holm) | Tek bölme yaygın | Modeller arası fark gerçek mi, şans mı |
| 3 – Zorunlu | Kalibrasyon: güvenilirlik diyagramı, ECE, Brier, NLL; sıcaklık ölçekleme | Biology 2026 (ECE, Brier, NLL); ders slayt 50 | Rastlamadık | Model "%90 eminim" dediğinde gerçekten %90 mı |
| 4 – Ana model | Swin-T ve ConvNeXt-T ince ayarı; güncel eğitim reçetesi (AdamW, warmup + cosine, label smoothing, EMA, TTA) | EKG–ViT (IVC 2025); Swin-T (Biology 2026) | ViT ve ensemble var | En yüksek doğruluk |
| 5 – Farklılaştırıcı | Temel model donmuş öznitelikleri: DINOv3, DINOv2, SigLIP 2 ve CLIP gömmeleri üzerinde LR / SVM / KNN; ince ayarla karşılaştırma | CLIP, LLM2CLIP, LLaVA değerlendirmesi ve donmuş-öznitelik probları (Sensors 2026); [VLM'den öznitelik damıtma (TJEECS 2023)](https://journals.tubitak.gov.tr/elektrik/vol31/iss6/14) | CLIP yalnızca sıfır-örnek; DINOv2/DINOv3 ve SigLIP 2'ye rastlamadık | Dersin klasik sınıflandırıcıları + güncel öznitelikler; GPU'suz bile koşar |
| 6 – Farklılaştırıcı | Hibrit füzyon: derin gömme + el yapımı çatlak öznitelikleri (koyu alan oranı, sırt/Frangi filtresiyle çizgi uzunluğu, GLCM); erken, geç ve kapılı füzyon | Görüntü–morfometrik füzyon, Swin-T + kapılı füzyon (Biology 2026); GLCM + SVM (2018) | Derin+derin füzyon var ([Al-Waisy](https://peerj.com/articles/cs-992)); derin+el yapımı füzyonuna ELPV'de rastlamadık | Hangi öznitelik ne katkı sağlıyor |
| 7 – Farklılaştırıcı | Bilgi damıtma + gerçek zamanlılık: Swin/ensemble öğretmen → MobileNetV3/EfficientNet-B0 öğrenci; ONNX + INT8; CPU'da ms/görüntü, parametre sayısı | [Öz-bilgi damıtmalı ProtoNet (IEEE Access 2024)](https://doaj.org/article/2d2a50f9f08c4574a5b727bad32e655e); gömülü demiryolu denetimi (ESAI'25); gerçek zamanlı LCD (JIM 2022) | NAS + KD var (%93,28) | Doğruluk–hız ödünleşimi |
| 8 – Bonus | Aktif öğrenme eğrisi: belirsizlik örneklemesi vs rastgele seçim | [Aktif öğrenme yöntemleri karşılaştırması (ICISNA 2023)](https://avesis.kocaeli.edu.tr/yayin/3373bb34-1c9f-423f-a1f8-0b8b9c0bb63a/a-comparative-analysis-of-active-learning-methods) | Rastlamadık | Aynı F1 için kaç etiket gerekiyor |
| 9 – Bonus | Belirsiz etiket deneyleri + konformal tahmin: emin olunmayan hücreyi uzmana yönlendirme | — (güvenilirlik ve insan-döngüde denetim) | [Başka bir EL veri setinde denenmiş (DTU, 2023)](https://backend.orbit.dtu.dk/ws/portalfiles/portal/333872349/FinalManuscript_2022_714_0602131208.pdf) | Gerçek denetim hattına yakın kullanım |

"Rastlamadık" ifadesi taramamızın sınırlı olduğunu belirtir; sunumda "bildiğimiz kadarıyla" diye söylenmeli.

**Deney merdivenine eklenecek deneyler** (her biri A ve B protokolünde, en az 3 seed)

| # | Deney | Karşılaştırma | Raporlanacak | Sonuç |
| --- | --- | --- | --- | --- |
| 17 | DINOv3 (ViT ve ConvNeXt sürümleri) ve DINOv2 donmuş gömme + LR / SVM / KNN | ImageNet ResNet-50 donmuş gömme; ince ayarlı modeller | Acc, F1, PR-AUC |  |
| 18 | SigLIP 2 ve CLIP ViT-B/16: sıfır-örnek ve donmuş gömme + LR | DINOv3; literatürdeki %83,5 sıfır-örnek | Acc, F1 |  |
| 19 | Füzyon: en iyi gömme + el yapımı çatlak öznitelikleri | Erken / geç / kapılı füzyon; tek başına gömme | F1, öznitelik önemleri |  |
| 20 | KD öğrencisi (EfficientNet-B0 veya MobileNetV3) | Öğretmen; KD'siz aynı öğrenci | Acc, ms/görüntü (CPU), parametre, MB |  |
| 21 | Sıcaklık ölçekleme | Ölçekleme öncesi/sonrası | ECE, Brier, NLL |  |
| 22 | Aktif öğrenme (donmuş DINOv3 + LR ile ucuz) | Belirsizlik vs rastgele; %5–%100 etiket | F1 eğrisi |  |
| 23 | Belirsiz etiketler | Şemalar: 0,5 / sıfır / yalnız-kesin; eğitim: katı / yumuşak (BCE) / regresyon (MSE) | F1, ECE |  |

**Hocanın makalelerinden alınan raporlama standardı**

- Seed'ler sabit ve yazılı (ör. 42, 43, 44); her sayı ortalama ± std.
- Modeller arası karşılaştırmada eşleştirilmiş test ve Holm düzeltmesi; anlamlı çıkmayan farklar "fark yok" diye dürüstçe yazılır.
- Hesap maliyeti: parametre sayısı, FLOPs/MACs, çıkarım süresi.
- Her sonucun yanında sınırlaması (ör. "tek seed", "mono'da ikiz denetimi yapılamadı"); hoca kendi makalelerinde de böyle yazıyor.

## Başarımı artırma teknikleri

Her teknik bir ablation satırıyla kanıtlanmalı: "X'i ekledik, kusurlu-sınıf recall'u şu kadar değişti". Kanıtlanamayan teknik sunumda anılmamalı; hoca "bunu neden ekledin, ne kazandırdı?" diye soracak.

| Teknik | Hangi problemi çözüyor | Nasıl ölçülür | Dikkat |
| --- | --- | --- | --- |
| CLAHE / histogram eşitleme | EL görüntülerinde düşük kontrast, ince çatlakların kaybolması | CLAHE'li vs CLAHE'siz aynı model | Parametreleri sadece eğitimde seçin |
| Veri artırma: döndürme (90° katı), yatay/dikey çevirme, hafif parlaklık | Az örnek, aşırı öğrenme | Eğitim/doğrulama kayıp arası açıklık daralıyor mu | Sadece eğitim setine uygulanır; busbar yönünü bozan aşırı dönüşümlerden kaçının |
| Sınıf ağırlığı (`class_weight`) veya focal loss | Kusurlu sınıf azınlıkta | Kusurlu-sınıf recall | Precision düşebilir; ikisini birlikte raporlayın |
| Transfer öğrenme + kademeli çözme (önce baş, sonra tüm ağ) | Az veriyle derin ağ | Sıfırdan CNN vs ImageNet ağırlıklı | Gri görüntüyü 3 kanala kopyalayın |
| Erken durdurma + öğrenme oranı planlaması (cosine/warmup, AdamW) | Kararlı eğitim, aşırı öğrenme | Kayıp eğrileri | Hocanın ViT makalesindeki ayarlarla aynı aile |
| Hiperparametre araması (GridSearchCV / küçük grid) | Elle tahmin | CV ortalaması ± std | Test setine asla bakmadan |
| Eşik ayarı | 0.5 varsayılanı recall için en iyi değil | Doğrulamada PR eğrisi üzerinde seçim | Seçilen eşik ve kriteri yazın (ör. recall ≥ 0.90 iken en yüksek precision) |
| Mono/poli ayrı analiz | Kristal tipine göre farklı doku | Alt grup başına F1 | Hata analizi slaytına malzeme |
| Grad-CAM ısı haritası | Model gerçekten çatlağa mı bakıyor, busbara mı? | Görsel doğrulama | "Doğru sebeple doğru" argümanı |

**Önerilen anlatı cümlesi:** "Baseline'da %X accuracy ama 0 recall vardı; GLCM+SVM ile recall Y'ye, transfer öğrenmeyle Z'ye, sınıf ağırlığı ve eşik ayarıyla W'ye çıktı; bu artışın bedeli precision'da şu kadar düşüş oldu." Hoca tam olarak bu "değişim → sonuç → bedel" zincirini duymak istiyor.

## Gösterilecek grafik ve tablolar

Hocanın laboratuvar kodu (Hafta 4–5, slayt 68–73) bu grafiklerin sklearn karşılıklarını zaten veriyor; aynı fonksiyonları kullanmak "derste anlatılanı uyguladık" mesajını verir.

| # | Grafik / tablo | Araç | Ne söylüyor |
| --- | --- | --- | --- |
| 1 | Akış blok diyagramı (veri → ön işleme → model → eşik → karar) | draw.io | Hocanın makalelerindeki Fig. 1 kalıbı |
| 2 | Sınıf dağılımı çubuk grafiği + mono/poli kırılımı | pandas / matplotlib | Dengesizliğin kanıtı |
| 3 | Örnek görüntü ızgarası: sağlam / çatlak, ön işleme öncesi-sonrası | matplotlib | EDA + CLAHE etkisi |
| 4 | Eğitim ve doğrulama kayıp/accuracy eğrileri (epoch ekseni) | Keras/PyTorch log | Aşırı öğrenme yok kanıtı |
| 5 | Karmaşıklık matrisi (seçilen eşikte) | `ConfusionMatrixDisplay` | Hangi hata tipi ne kadar |
| 6 | `classification_report` (sınıf başına P/R/F1 + support) | sklearn | Accuracy tek başına değil |
| 7 | ROC eğrileri, tüm modeller tek grafikte | `RocCurveDisplay` | Ayırt edicilik karşılaştırması |
| 8 | Precision–Recall eğrileri, tüm modeller + seçilen eşik işaretli | `PrecisionRecallDisplay` | Nadir sınıfta asıl önemli eğri |
| 9 | Eşiğe göre precision/recall/F1 eğrisi | numpy | Eşik seçiminin gerekçesi |
| 10 | Deney merdiveni sonuç grafiği: model başına recall/F1, CV ortalaması ± std hata çubuğuyla | matplotlib | "Nasıl artırdık" tek bakışta |
| 11 | Ablation tablosu (augmentation, sınıf ağırlığı, CLAHE açık/kapalı) | tablo | Her tekniğin katkısı |
| 12 | Hiperparametre tablosu (model başına) | tablo | Hocanın makale formatı |
| 13 | Hata analizi: yanlış negatif ve yanlış pozitif örnekler + Grad-CAM | matplotlib | Zorunlu hata analizi slaytı |
| 14 | Protokol A (katmanlı rastgele) vs protokol B (ardışık blok) skor farkı | tablo | Sızıntıyı anladığımızın kanıtı |
| 15 | Literatür karşılaştırma tablosu (ELPV üzerindeki yayınlar) | tablo | Hocanın makalelerindeki Table III kalıbı |

**Farklılaştırıcı tekniklerin grafikleri**

| # | Grafik | Ne söylüyor |
| --- | --- | --- |
| 16 | İkiz hücre korelasyonu histogramı (iki tepeli) + 3 örnek ikiz çift ve 1 rastgele çift | Sızıntı denetiminin kanıtı |
| 17 | Model başına A ve B protokolü skorları, yan yana çubuk + hata çubuğu (seed std) | Literatür skorunun ne kadarı sızıntı |
| 18 | Güvenilirlik diyagramı, sıcaklık ölçekleme öncesi ve sonrası (ECE değeriyle) | Olasılıkların güvenilirliği |
| 19 | Doğruluk–gecikme saçılım grafiği (x: ms/görüntü, y: F1, nokta boyutu: parametre) | KD öğrencisinin yeri; gerçek zamanlılık |
| 20 | Aktif öğrenme eğrisi: etiket oranına göre F1, belirsizlik vs rastgele | Etiket verimliliği |
| 21 | Öğrenme eğrisi: eğitim seti boyutuna göre eğitim/doğrulama skoru | Daha fazla veri yarar mı, aşırı öğrenme var mı |
| 22 | t-SNE/UMAP: DINOv3 gömmeleri, kusurlu/sağlam ve mono/poli renkli | Temel model özniteliklerinin sınıfları ayırıp ayırmadığı |
| 23 | Seed'ler arası dağılım (kutu grafiği) + Holm düzeltmeli p-değerleri tablosu | Farkların anlamlılığı |

Grafiklerde eksen etiketleri ve hangi sınıfın pozitif olduğu yazılı olmalı; hoca slayt 70'te "PR yorumu hangi etiketin pozitif olduğuna bağlı" uyarısını yapıyor.

## Sunum akışı

Sıra hocanın derste söylediği dört başlığı izliyor (amaç → veri seti → önceki çalışmalar ve boşluklar → uygulama ve iyileştirme); en ağır kısım dördüncü başlık. Yaklaşık 16 slayt.

1. **Projenin amacı** — EL görüntülerinde kusurlu hücre tespiti; manuel denetimin yavaş ve öznel olması; hedef: aynı protokolde %88,42'yi geçmek.
2. **Veri seti** — Hazır veri seti (ELPV): kaynak, lisans, 2.624 hücre, 44 modül, mono/poli, dört değerli etiket. Neden kendimiz oluşturmadık: EL kamerası ve uzman etiketi gerekir.
3. **EDA** — Sınıf dağılımı tablosu, örnek görüntüler, belirsiz etiketler, busbar problemi, k-means ile etiketsiz kümeleme (Hafta 10).
4. **Önceki çalışmalar** — Etiket şemaları tablosu, sonuç tablosu ve literatürdeki tutarsızlıklar.
5. **Boşluklar** — Beş madde; projenin her birine verdiği cevap.
6. **Bölme ve sızıntı** — İkiz hücre denetimi (histogram + örnek çiftler), protokol A ve B; test setinin kilitli tutulması.
7. **Ön işleme ve öznitelikler** — CLAHE, boyutlandırma, HOG/LBP/GLCM, normalizasyonun yalnızca eğitime fit edilmesi.
8. **Baseline** — %68,7 accuracy, 0 recall: "accuracy neden yetmez".
9. **Klasik modeller (Hafta 4–11)** — LR, KNN, SVM, RF, MLP: parametre aramaları ve sonuçlar.
10. **CNN ve transfer öğrenme (Hafta 12–14)** — Sığ CNN, VGG-19 tekrarı, EfficientNet; eğitim/doğrulama eğrileri.
11. **Güncel teknikler** — ConvNeXt, Swin/ViT, DINOv3/SigLIP 2 donmuş öznitelikler, derin + el yapımı füzyon, bilgi damıtma ve gecikme ölçümü, ensemble + TTA; kalibrasyon ve seed'ler arası anlamlılık testleri.
12. **Deney merdiveni sonuç grafiği** — Model başına accuracy/F1, CV ortalaması ± std; literatür çizgileri (%88,42 ve %93) işaretli.
13. **ROC, PR eğrileri ve eşik seçimi** — Tüm modeller üst üste; seçilen eşikte karmaşıklık matrisi.
14. **Ablation** — Augmentation, sınıf ağırlığı, yumuşak etiket, CLAHE açık/kapalı.
15. **Hata analizi** — Yanlış negatifler, Grad-CAM, mono/poli kırılımı, A–B protokol farkı.
16. **Sonuç ve sınırlamalar** — Kilitli testteki tek sonuç, literatürle kıyas, modül bilgisinin yokluğu, gelecek iş (YOLO, gömülü cihaz).

Hoca "nereye geldiniz" dediğinde o anki aşamanın "Çıktı" satırındaki tablo ve grafikler gösterilir: Aşama 1 sonrası EDA ve ikiz bulgusu (slayt 3, 6), Aşama 2–3 sonrası baseline + klasik modeller (8–9), Aşama 4 sonrası derin model sonuçları ve eğrileri (10), Aşama 5–6 sonrası iyileştirmeler ve güvenilirlik (11–14). Her iki grup üyesi her slaytı anlatabilmeli.

## Hocanın sorabileceği sorular

Sorular, hocanın ders sonu tartışma sorularından (slayt 70, 77–83) ve yayın konularından türetildi. Cevapları kendi sayılarınızla doldurun.

| Soru | Cevabın iskeleti |
| --- | --- |
| Neden accuracy değil de recall/F1? | Kusurlu sınıf azınlıkta; baseline %X accuracy ama 0 recall. Kaçırılan çatlak, yanlış alarmdan pahalı. |
| Pozitif sınıfınız hangisi? | Kusurlu = 1. Tüm P/R/PR-AUC bu sınıf için. |
| Train/test'i nasıl böldünüz, sızıntı var mı? | Literatürle kıyas için orijinal makalenin %75/%25 katmanlı bölmesi (A); sızıntı denetimi için ardışık blok bazında grup bölme (B). İkisi arasındaki fark şu kadar. |
| Test setine kaç kez baktınız? | Bir kez, tüm kararlar kilitlendikten sonra. |
| Eşiği nasıl seçtiniz? | Doğrulama katlarında; kriter: recall ≥ hedef iken en yüksek precision. 0.5 yerine şu değer. |
| Normalizasyonu nerede fit ettiniz? | Sadece eğitim verisinde; pipeline içinde. |
| Augmentation'ı neden ve nereye uyguladınız? | Sadece eğitime; aşırı öğrenmeyi azalttı, kayıp eğrisi arası şu kadar daraldı. |
| ROC-AUC 0.95 ise accuracy %95 midir? | Hayır (slayt 83). AUC sıralama kalitesi, accuracy belirli eşikte doğru oranı. |
| Neden PR eğrisi de gösterdiniz? | Nadir pozitif sınıfta PR, precision bedelini doğrudan gösterir. |
| ViT neden CNN'den iyi/kötü? | Veri az ise ViT'in tümevarımsal önyargısı zayıf; önceden eğitim olmadan zorlanır. Sonucunuza göre açıklayın. |
| Model gerçekten çatlağa mı bakıyor? | Grad-CAM örnekleri; busbara baktığı hata vakaları. |
| En çok hangi örneklerde hata yapıyor? | Hata analizi: ince mikroçatlaklar, poli kristal dokusu, belirsiz etiketler. |
| Sonuç farkları anlamlı mı? | CV ortalaması ± std; çok küçük farklardan iyileşme iddia etmiyoruz (slayt 54). |
| Gerçek zamanlı çalışır mı? | Görüntü başına ms ve donanım; hafif model (EfficientNet-B0 / YOLO11n) tercihi. |
| Tekrarlanabilir mi? | Seed, sabit bölme dosyası, sürüm bilgisi, yukarıdan aşağı çalışan notebook. |
| Bu kodun her satırı ne yapıyor? | Hoca "öğrenciler her satırı açıklayabilmeli" diyor (Hafta 3); notebook'ta her bloğun üstünde açıklama hücresi olsun. |

**Literatür ve hedefle ilgili ek sorular**

| Soru | Cevabın iskeleti |
| --- | --- |
| %98 raporlayan çalışma var, siz neden daha düşüksünüz? | O çalışmanın bölmesi tarif edilmiyor; biz orijinal protokolü (A) birebir uygulayıp sonucumuzu doğrudan %88,42 ile kıyasladık ve ayrıca daha sıkı B protokolünü raporladık. |
| Orijinal sonucu kendiniz üretebildiniz mi? | Deney #8: VGG-19 ile makaledeki ayarlar; bulunan sonuç ve farkın nedeni. |
| Veri setini neden kendiniz oluşturmadınız? | EL görüntüleme karanlık ortam, özel kamera ve uzman etiketi ister; ELPV uzman etiketli, açık lisanslı ve literatürde kıyas noktası var. |
| 0,33 ve 0,67 etiketlerini ne yaptınız? | Ana görevde 0,5 eşiğiyle ikiliye çevirdik (literatürle kıyas için); ayrıca yumuşak etiketle eğitip farkı ölçtük (deney #11). |
| Hücrelerin modül bilgisi yokken sızıntıyı nasıl kontrol ettiniz? | Ardışık dosya blokları + doku korelasyonuyla bulunan ikiz hücre grupları aynı tarafta tutuldu (B); A ile B farkı sızıntının etkisini gösteriyor. |
| Neden KNN/SVM gibi eski yöntemleri de denediniz? | Derste görülen her yöntemin bu problemdeki yerini göstermek ve derin öğrenmenin kazancını ölçmek için; SVM aynı zamanda orijinal makalenin yöntemi. |
| Nereye geldiniz? | O haftanın deney merdiveni tablosu ve son grafikler. |

**Farklılaştırıcı tekniklerle ilgili sorular**

| Soru | Cevabın iskeleti |
| --- | --- |
| İkiz hücreleri nasıl buldunuz, emin misiniz? | Busbar/parmak yapısı çıkarıldıktan sonra tane dokusu korelasyonu; dağılım iki tepeli; örnek çiftler görsel olarak aynı. Eşik sezgisel, mono hücrelerde yöntem çalışmıyor: bunu sınırlama olarak söylüyoruz. |
| İkizlerin etiketi neden bazen farklı? | Çatlak gibi kusurlar sonradan (dışsal) oluşur; aynı külçeden gelen iki wafer'dan biri çatlayıp diğeri sağlam kalabilir. Bu yüzden ikizlerin %11'inde etiket farklı. |
| DINOv3 donmuş öznitelikleri neden denediniz? | Az veride güçlü genel amaçlı öznitelik; dersteki KNN/SVM/LR'yi güncel özniteliklerle birleştiriyor; sizin CLIP çalışmanızdaki donmuş-öznitelik problarıyla aynı mantık. |
| Model farkları istatistiksel olarak anlamlı mı? | 3+ seed, fold bazında eşleştirilmiş test + Holm; test setinde McNemar. Anlamlı olmayanları öyle raporladık. |
| Olasılıklarınız kalibre mi? | Güvenilirlik diyagramı ve ECE; sıcaklık ölçekleme sonrası ECE şu kadar düştü. |
| Bu model sahada/gömülü cihazda çalışır mı? | KD öğrencisi: şu kadar ms/görüntü CPU'da, şu kadar MB; öğretmene göre doğruluk kaybı şu kadar. |

## Kaynaklar

**Ders materyalleri (yüklenen arşiv):** Hafta 1–2 Introduction to Machine Learning (72 slayt); Hafta 3 Linear Regression Code Walkthrough (15 slayt); Hafta 4–5 Classification and Logistic Regression + Model Evaluation (85 slayt).

**Hocanın yayınları**

- [Küçükmanisa – AVESİS yayın listesi](https://avesis.kocaeli.edu.tr/ayhan.kucukmanisa/publications)
- [Küçükmanisa – DergiPark profili](https://dergipark.org.tr/tr/pub/@akucukmanisa)
- [Çelik, Küçükmanisa vd. (2022) A real-time defective pixel detection system for LCDs using deep learning based object detectors, J. Intelligent Manufacturing 33(4)](https://link.springer.com/article/10.1007/s10845-020-01704-9)
- [Çelik, Küçükmanisa vd. (2021) LCD pixel defect detection using shallow CNN based approach, INISTA](https://avesis.kocaeli.edu.tr/yayin/17def84e-b069-42dc-8f34-1d39b88ab738/lcd-pixel-defect-detection-using-shallow-cnn-based-approach)
- [Kilimci, Yalcin, Küçükmanisa, Mishra – Heart disease detection using vision-based transformer models from ECG images (arXiv; IVC 2025)](https://arxiv.org/abs/2310.12630v1)
- [Küçükmanisa, Tarım, Urhan (2019) Real-time illumination and shadow invariant lane detection on mobile platform, J. Real-Time Image Processing](https://avesis.kocaeli.edu.tr/yayin/de2a9b7c-a4ea-4292-9b24-8aff850b7bc5/real-time-illumination-and-shadow-invariant-lane-detection-on-mobile-platform)
- [Oğuz, Küçükmanisa vd. (2022) A deep learning based fast lane detection approach, Chaos, Solitons and Fractals](https://avesis.kocaeli.edu.tr/yayin/a38fd781-a349-4895-8894-421f016759dd/a-deep-learning-based-fast-lane-detection-approach)

**Güneş paneli veri setleri ve güncel çalışmalar**

- [Identifying defective solar cells in EL images using deep feature representations (PeerJ CS, 2022) – ELPV kullanımı](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9138174/)
- [Weakly supervised segmentation of cracks on solar cells (arXiv 2001.11248) – ELPV modül sayısı, busbar sorunu](https://arxiv.org/pdf/2001.11248)
- [Demir (2025) Enhancing defect classification in solar panels with EL imaging, IEEE Access – ELPV 2 ve 4 sınıf](https://doaj.org/article/dcd34e5b40e449dcbbccb20c87fb3e7a)
- [PVEL-AD veri seti (GitHub)](https://github.com/binyisu/PVEL-AD)
- [YOLO-PV: YOLO11n tabanlı PV kusur tespiti (Energies, 2025)](https://www.mdpi.com/1996-1073/18/20/5489)
- [AE-YOLO: PVEL-AD üzerinde YOLOv11 (Materials, 2025)](https://mdpi.com/1996-1944/18/23/5404)
- [A benchmark for crack segmentation in EL images (LBNL/NREL)](https://www.osti.gov/biblio/1871275)
- [Benchmark dataset for EL defect semantic segmentation (Systems and Soft Computing, 2023)](https://doaj.org/article/ddf0c876a3754064870a98960b3147cf)

**ELPV veri seti ve ELPV üzerindeki sonuçlar**

- [ELPV veri seti (GitHub, zae-bayern)](https://github.com/zae-bayern/elpv-dataset)
- [Deitsch vd. (2019) Automatic classification of defective photovoltaic module cells in electroluminescence images, Solar Energy 185 (arXiv 1807.02894)](https://ar5iv.arxiv.org/html/1807.02894)
- [A lightweight network for PV cell defect detection based on NAS and knowledge distillation (arXiv 2302.07455)](https://arxiv.org/pdf/2302.07455)
- [LBNL: EL görüntü analizi derlemesi (Akram vd. %93,02 aktarımı)](https://escholarship.org/content/qt2mt97497/qt2mt97497.pdf?t=rrmbcm)
- [Lumi-Transformer model kartı (Hugging Face)](https://huggingface.co/UNSW-MasterAI/Lumi-Transformer)
- [Tella vd. (2025) Solar PV panel cells defects classification using deep learning ensemble methods, Case Studies in Thermal Engineering](https://doaj.org/article/4f4207069daf4fdbbc227fab52bbd502)
- [Çok modlu LLM ile PV görüntü sınıflandırma (ELPV sıfır-örnek %83,5)](https://escholarship.org/content/qt4jz940jk/qt4jz940jk.pdf)

**Farklılaştırıcı teknikler için kaynaklar**

- [Küçükmanisa, Kilimci, Duvar, Dinçer (2026) Image–Morphometric Learning for ZooScan Object Size Classification: Source-Verified Target Auditing and Fusion Reanalysis, Biology 15(22)](https://www.mdpi.com/2079-7737/15/22/2088)
- [Mohmand, Kilimci, Küçükmanisa (2026) Systematic Evaluation of CLIP, LLM2CLIP, and LLaVA-Enhanced CLIP for Multimodal Disaster Classification, Sensors 26(21)](https://avesis.kocaeli.edu.tr/yayin/64662bc9-68ec-42dd-958a-d9ae7f9015c4/systematic-evaluation-of-clip-llm2clip-and-llava-enhanced-clip-for-multimodal-disaster-classification)
- [Küçükmanisa, Korkmaz, Dalgın (2026) Vision-Based Counting of Stacked MDF and Particleboard Panels, Sensors 26(22)](https://www.mdpi.com/1424-8220/26/22/7112)
- [Habib, Küçükmanisa, Urhan (2024) Enhanced ProtoNet With Self-Knowledge Distillation for Few-Shot Learning, IEEE Access 12](https://doaj.org/article/2d2a50f9f08c4574a5b727bad32e655e)
- [Çelik, Küçükmanisa, Urhan (2023) Feature distillation from vision-language model for semisupervised action classification, Turkish J. Elec. Eng. & CS 31(6)](https://journals.tubitak.gov.tr/elektrik/vol31/iss6/14)
- [Durgunlu, Küçükmanisa (2023) A Comparative Analysis of Active Learning Methods, ICISNA](https://avesis.kocaeli.edu.tr/yayin/3373bb34-1c9f-423f-a1f8-0b8b9c0bb63a/a-comparative-analysis-of-active-learning-methods)
- [Erdeniz, Küçükmanisa (2025) Real-Time Railway Maintenance Inspection on Embedded Devices, ESAI'25](https://avesis.kocaeli.edu.tr/yayin/539bb01f-3d59-43fd-9cb8-0dee0c9e7676/real-time-railway-maintenance-inspection-on-embedded-devices)
- [Al-Waisy vd. (2022) Identifying defective solar cells in EL images using deep feature representations, PeerJ CS](https://peerj.com/articles/cs-992)
- [Improving deep learning-based defect classification in solar cells using conformal prediction (DTU, IEEE PVSC 2023)](https://backend.orbit.dtu.dk/ws/portalfiles/portal/333872349/FinalManuscript_2022_714_0602131208.pdf)
- [Torpey (2024) A large-scale evaluation of pretraining paradigms for EL solar cell defect detection (arXiv 2402.17611)](https://arxiv.org/html/2402.17611v1)

* [DINOv3 (Meta, Ağustos 2025; TMLR, Nisan 2026)](https://ai.meta.com/research/publications/dinov3/)
* [DINOv3 tanıtım sayfası: ViT ve cihaz için ConvNeXt sürümleri](https://ai.meta.com/research/dinov3/)

**Kendi analizlerimiz:** ELPV EDA ve ikiz hücre denetimi (labels.csv ve görüntüler üzerinde, 4 Aralık 2026); kod notebook'a eklenecek.

**Ders bilgileri:** Ders izlencesi ve değerlendirme ölçütleri (sistem ekran görüntüsü); hocanın sözlü sunum talimatları (ders defteri notu).
