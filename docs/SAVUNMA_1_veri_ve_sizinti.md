# Savunma rehberi · Bölüm 1: Veri ve sızıntı denetimi (NB01)
> **19 Aralık güncellemesi:** Proje 3 modele sadeleştirildi (SVM, EfficientNet-B0, DINOv2). Notebook artık `notebooks/01_veri_ve_bolme.ipynb`; **9. bölüm (k-means) sunumdan ve notebook'tan çıkarıldı**, bu rehberde atlayın. Diğer bölümler geçerli.


Dosya: `notebooks/01_veri_ve_sizinti_denetimi.ipynb` · Sunumdaki yeri: slayt 1–3 (problem, veri, deney tasarımı)

Her başlıkta aynı sıra var: **Ne yapıyoruz → Kod satır satır → Çıktıyı nasıl okuyoruz → Neden böyle yaptık → Hoca sorarsa.** En sonda bu bölümün terim sözlüğü ve toplu soru listesi var.

---

## 0. Bu bölümün amacı (tek cümle)

> "Model kurmadan önce veriyi tanıdık, ölçüleri seçtik ve eğitim–test ayrımının adil olduğundan emin olduk. Bu sırada veri setinde, önceki çalışmaların fark etmediği bir sızıntı bulduk: ikiz hücreler."

Bu bölüm neden önemli? Hocanın derste söylediği gibi sonuç, ancak deney düzeni doğruysa anlamlıdır. Test kümesi sızdırıyorsa %98 bile bir şey ifade etmez. NB01, projenin geri kalanının güvenilir olmasını sağlayan bölüm.

---

## 1. Kurulum ve altyapı (1. ve 2. kod hücreleri)

### Ne yapıyoruz
Kodu Colab'a indiriyoruz, kütüphaneleri kuruyoruz, rastgeleliği sabitliyoruz, yazılım sürümlerini kaydediyoruz.

### Kod
```python
COLAB = 'google.colab' in sys.modules        # Colab'da mıyız?
if COLAB:
    !git clone ... ; %cd ... ; !pip install -q -r requirements.txt   # kodu indir, kütüphaneleri kur
sys.path.insert(0, 'src')                    # src/ klasöründeki kendi kodlarımızı (ortak.py) görünür yap

ortak.tohum_ayarla(ortak.ANA_SEED)           # ANA_SEED = 42
for satir in ortak.surumleri_kaydet(): print(satir)
```
- `tohum_ayarla(42)`: Python, NumPy ve PyTorch'un rastgele sayı üreteçlerini 42 ile başlatır. Rastgele bölme, rastgele örnek seçimi ve modellerin başlangıç ağırlıkları her çalıştırmada aynı olur.
- `surumleri_kaydet()`: Python ve kütüphane sürümlerini (`numpy`, `pandas`, `sklearn`, `skimage`...) ekrana ve `results/surumler.txt` dosyasına yazar.
- `src/ortak.py`: Bütün notebook'ların paylaştığı fonksiyonlar burada. En önemlisi `degerlendir()`: **bütün modeller aynı fonksiyonla ölçülüyor**, böylece karşılaştırma adil oluyor.

### Neden
- **Tekrarlanabilirlik** (reproducibility): Başka biri aynı kodu çalıştırınca aynı sayıları almalı. Ders PDF'inde "seed ve yazılım sürümlerini raporlayın" maddesi var.
- **Neden 42?** Özel bir anlamı yok; yaygın bir gelenek. Önemli olan sabit olması. Derin modellerde sonucun seed'e bağlı olup olmadığını görmek için 42, 43, 44 ile üç kez tekrarladık.

### Hoca sorarsa
- **"Seed ne işe yarıyor?"** → "Rastgele işlemlerin başlangıç noktası. Sabitleyince bölme ve eğitim her seferinde aynı oluyor, sonuçlar tekrar üretilebiliyor. Sonucun seed'e bağlı olmadığını göstermek için üç seed ile tekrarlayıp ortalama ± std verdik."
- **"Neden ortak bir değerlendirme fonksiyonu?"** → "Her model farklı bir metrik hesaplama koduyla ölçülürse küçük farklar koddan gelebilir. Hepsini tek fonksiyonla ölçtük."

---

## 2. Veriyi yükleme (3. kod hücresi)

### Ne yapıyoruz
ELPV veri setini indirip belleğe alıyoruz.

### Kod
```python
goruntuler, meta = ortak.veri_yukle()
print('Görüntüler:', goruntuler.shape, goruntuler.dtype)    # (2624, 300, 300) uint8
meta.head()
```
`veri_yukle()` içeride `elpv_dataset` paketinin `load_dataset()` fonksiyonunu çağırıyor; görüntüleri, kusur olasılıklarını ve tipleri alıp bir tabloya (`meta`) koyuyor.

### Çıktıyı okuma
- `(2624, 300, 300)`: 2.624 görüntü, her biri 300 satır × 300 sütun piksel.
- `uint8`: Her piksel 0–255 arası tam sayı (8 bit). 0 siyah, 255 beyaz. **Bilgisayar için bir görüntü, 300×300'lük bir sayı tablosudur.**
- `meta` tablosu, her satır bir görüntü:

| sütun | anlamı |
|---|---|
| `idx` | 0–2623 arası sıra numarası; görüntüye bu numarayla ulaşıyoruz (`goruntuler[idx]`) |
| `dosya` | Orijinal dosya adı (`cell0001.png` ...) |
| `olasilik` | Uzmanın verdiği kusur olasılığı: 0, 1/3, 2/3, 1 |
| `tip` | `mono` (tek kristal) ya da `poly` (çok kristal) |
| `sinif4` | Olasılığın 0–3 arası sınıf karşılığı |

### Veri hakkında bilinmesi gerekenler
- **Kaynak:** Deitsch ve ark., 2019 ("Automatic classification of defective photovoltaic module cells in electroluminescence images"). 44 güneş modülünden kesilmiş hücreler. Lisans: CC BY-NC-SA 4.0 (ticari olmayan kullanıma açık).
- **EL (elektrolüminesans) görüntüleme:** Modüle ters yönde akım verilir, silisyum yakın kızılötesinde ışık yayar, özel kamerayla çekilir. **Akım geçen yer parlak, çatlak veya kopuk yer karanlık.** Yani model "olmaması gereken karanlık çizgi ve alanları" arıyor.
- **Mono / poli:** Mono hücre tek bir silisyum kristalinden; yüzeyi düz. Poli hücre birçok küçük kristalden; yüzeyinde kristal tanelerinin oluşturduğu mozaik bir doku var. Tane sınırları ince karanlık çizgiler gibi göründüğü için çatlakla karışabilir → poli hücreler daha zor.

### Hoca sorarsa
- **"Veri setiniz ne, nereden?"** → "ELPV: 2.624 elektrolüminesans hücre görüntüsü, 300×300 gri, 44 modülden. Deitsch ve arkadaşlarının 2019 çalışmasıyla yayınlanmış, CC BY-NC-SA lisanslı. Her hücre için uzmanın verdiği kusur olasılığı ve hücre tipi var."
- **"Girdi ne, çıktı ne?"** → "Girdi 300×300 gri bir hücre görüntüsü. Çıktı ikili bir sınıf: kusurlu ya da sağlam. Model aslında bir kusur olasılığı veriyor, biz bunu bir eşikle karara çeviriyoruz."
- **"Problem türü ne?"** → "Denetimli (supervised) ikili sınıflandırma. Etiketli örneklerden öğreniyoruz."
- **"Veri türü ne?"** → "Görüntü verisi, yapılandırılmamış veri. Tablo verisinde olduğu gibi hazır sütunlar yok; özniteliği ya biz çıkarıyoruz (NB02) ya da derin ağ öğreniyor (NB03–04)."

---

## 3. Etiket dağılımı ve etiket şemaları (4. bölüm)

### Ne yapıyoruz
Hangi etiketten ve hangi tipten kaç görüntü olduğunu sayıyoruz; dört değerli etiketi ikiye çevirmenin farklı yollarını karşılaştırıyoruz.

### Kod
```python
tablo = pd.crosstab(meta['olasilik'], meta['tip'], margins=True)   # çapraz sayım tablosu
```
`crosstab`: Satırlarda olasılık, sütunlarda tip; her hücrede kaç görüntü olduğu.

| olasılık | mono | poli | toplam |
|---|---|---|---|
| 0 | 588 | 920 | 1.508 |
| 1/3 | 117 | 178 | 295 |
| 2/3 | 56 | 50 | 106 |
| 1 | 313 | 402 | 715 |
| toplam | 1.074 | 1.550 | 2.624 |

```python
y, maske = ortak.etiket(meta, sema)     # sema: 'esik05', 'sifir', 'kesin', 'dort'
```
`etiket()` fonksiyonu (src/ortak.py):
```python
if sema == "esik05":  y = (p >= 0.5).astype(int)          # 2/3 ve 1 → kusurlu (ANA GÖREV)
elif sema == "sifir": y = (p > 0).astype(int)             # 0 dışındaki her şey kusurlu
elif sema == "kesin": maske = np.isin(p, [0, 1]); y = (p == 1)   # 1/3 ve 2/3 hiç kullanılmaz
elif sema == "dort":  y = meta["sinif4"]                  # 4 sınıf
```

| şema | kullanılan hücre | sınıflar (sağlam / kusurlu) | kusurlu oranı |
|---|---|---|---|
| **0,5 eşiği (ana görev)** | 2.624 | 1.803 / 821 | **%31,3** |
| sıfır eşiği | 2.624 | 1.508 / 1.116 | %42,5 |
| yalnız kesin etiketler | 2.223 | 1.508 / 715 | %32,2 |
| 4 sınıf | 2.624 | 1.508 / 295 / 106 / 715 | — |

### Neden 0,5 eşiği?
1. **Mantık:** 2/3 "uzman daha çok kusurlu diyor", 1/3 "daha çok sağlam diyor". Ortadan kesmek doğal.
2. **Karşılaştırılabilirlik:** Orijinal makale de bu kuralı kullanıyor. Başka bir kural seçseydik problem değişirdi; %88,42 ile kıyaslayamazdık.
3. **Veri kaybı yok:** "Yalnız kesin etiketler" 401 hücreyi atıyor; hem veri azalıyor hem de zor örnekler yok sayılıyor, yani sınav kolaylaşıyor.

Dürüst not: Diğer şemaların yalnızca sayılarını çıkardık; onlarla ayrıca model eğitmedik.

### İki "eşik"i karıştırmayın
- **Etiket eşiği (burada, 0,5):** Uzmanın olasılığını kusurlu/sağlam etiketine çevirir. Veri tanımının parçası; sabit.
- **Karar eşiği (NB04–05):** *Modelin* verdiği olasılığı karara çevirir. Onu doğrulama kümesinde ayarladık (DINOv2 için 0,22).

### Hoca sorarsa
- **"1/3 ve 2/3'leri nasıl ele aldınız?"** → "0,5 eşiğiyle: 2/3 kusurlu, 1/3 sağlam. Bu orijinal makalenin kuralı; karşılaştırma için aynısını kullandık. Bu belirsiz 401 hücre en zor örnekler; hata analizinde de 2/3 etiketlilerin yalnızca %59'unu yakalayabildiğimizi gördük."
- **"Neden belirsizleri atmadınız?"** → "Atarsak sınav kolaylaşır ve gerçek kullanımı yansıtmaz; fabrikada belirsiz hücreler de gelir."

---

## 4. Dengesizlik, baseline ve metrikler (grafik 01)

### Kod
```python
y05, _ = ortak.etiket(meta, 'esik05')
print(f"Her hücreye 'sağlam' diyen model: accuracy = {1 - y05.mean():.1%}, kusurlu recall = 0")
```
`y05.mean()` kusurlu oranı (0,313). Her şeye "sağlam" diyen model sağlamların hepsini doğru bilir: accuracy = 1 − 0,313 = **%68,7**.

### Grafik 01'i okuma
- **Sol panel:** Her olasılık seviyesinde mono (mavi) ve poli (turuncu) hücre sayısı. Sağlamlar çoğunlukta; 1/3 ve 2/3 az.
- **Sağ panel:** 0,5 eşiğinden sonra: 1.803 sağlam (%68,7), 821 kusurlu (%31,3).

### Çıkan ders: dengesiz veri ve accuracy tuzağı
- İki sınıfın sayısı eşit değil: **sınıf dengesizliği** (class imbalance).
- Hiçbir şey öğrenmeyen **çoğunluk sınıfı modeli** %68,7 accuracy alır ama **hiç çatlak bulmaz**. Bu bizim **baseline**'ımız: her model en az bunu geçmeli.
- Bu yüzden accuracy tek başına yetmez; kusurlu sınıf için şu ölçüler de lazım:

**Karışıklık matrisi** (confusion matrix) dört sayıdan oluşur:

| | model "sağlam" dedi | model "kusurlu" dedi |
|---|---|---|
| **gerçekte sağlam** | TN (doğru negatif) | FP (yanlış alarm) |
| **gerçekte kusurlu** | FN (kaçırılan çatlak) | TP (yakalanan çatlak) |

| ölçü | formül | anlamı | bizim için |
|---|---|---|---|
| **Accuracy** | (TP+TN) / hepsi | Toplam doğru oranı | Dengesiz veride yanıltıcı |
| **Recall** (duyarlılık) | TP / (TP+FN) | Gerçek çatlakların kaçını yakaladık | **En kritik**: kaçan çatlak, bozuk panel demek |
| **Precision** (kesinlik) | TP / (TP+FP) | "Kusurlu" dediklerimizin kaçı gerçekten kusurlu | Düşükse boşuna alarm verilir |
| **F1** | 2·P·R / (P+R) | Precision ve recall'un harmonik ortalaması | **Ana ölçümüz**: ikisi de iyi olmalı |
| **Specificity** | TN / (TN+FP) | Sağlamların kaçını doğru bildik | Sağlam sınıfın recall'u |
| **Macro-F1** | iki sınıfın F1 ortalaması | Sınıflara eşit ağırlık | Hocanın örneğindeki ölçü; biz de raporluyoruz |
| **ROC-AUC** | — | Eşikten bağımsız ayırma gücü; 0,5 rastgele, 1 mükemmel | Modelleri eşikten bağımsız kıyaslamak için |

**Örnek (son test sonucumuz, DINOv2):** 210 kusurlu hücrenin 182'si yakalandı (recall 0,867), "kusurlu" dediği 211 hücrenin 182'si gerçekten kusurlu (precision 0,863), F1 0,865.

### Hoca sorarsa
- **"Neden accuracy değil F1?"** → "Veri dengesiz; her şeye sağlam diyen model %68,7 accuracy alıyor ama çatlak bulamıyor. F1 kusurlu sınıfın hem precision'ını hem recall'unu içeriyor; azınlık sınıftaki başarıyı ölçüyor."
- **"Neden macro-F1 değil?"** → "Sizin örneğinizde 10 sınıf dengeliydi ve hepsi eşit önemdeydi. Bizde kusurlu sınıf azınlıkta ve daha önemli; çatlak kaçırmak, yanlış alarmdan pahalı. Bu yüzden ana ölçü kusurlu sınıf F1. Macro-F1'i de tablolarda raporladık."
- **"Baseline'ınız ne?"** → "Çoğunluk sınıfı modeli: %68,7 accuracy, recall 0. Ayrıca NB02'de görüntü işleme kurallarıyla bir kural tabanlı baseline kurduk."
- **"Precision ile recall arasında nasıl bir ilişki var?"** → "Genelde ödünleşim (trade-off) var: eşiği düşürünce recall artar, precision düşer. NB04–05'te bunu eşik ayarıyla gösterdik."

---

## 5. Örnek görüntüler (grafik 02)

### Kod
```python
rng = np.random.default_rng(ortak.ANA_SEED)      # seed'li rastgele seçim → her seferinde aynı örnekler
for r, s4 in enumerate(range(4)):                 # satırlar: olasılık 0, 1/3, 2/3, 1
    for c, t in enumerate(['mono']*3 + ['poly']*3):    # ilk 3 sütun mono, son 3 poli
        aday = meta.index[(meta.sinif4 == s4) & (meta.tip == t)]
        i = rng.choice(aday)                      # o gruptan rastgele bir görüntü
        a.imshow(goruntuler[i], cmap='gray', vmin=0, vmax=255)
```

### Grafikte neye bakılır
- **Yatay, kalın, düzenli koyu çizgiler:** **Busbar**; akımı toplayan metal şeritler. Kusur **değil**, her hücrede var.
- **Çok ince dikey çizgiler:** Parmak teller (finger), yine normal.
- **İnce, düzensiz, çoğunlukla çapraz koyu çizgiler:** **Çatlak**.
- **Büyük koyu alanlar:** Elektriksel olarak kopmuş bölge (çatlağın bir parçayı ayırması).
- **Poli hücrelerde mermer gibi doku:** Kristal taneleri; normal ama çatlağı gizleyebiliyor.

### Hoca sorarsa
- **"Kusur nasıl görünüyor?"** → Grafikteki 1 olasılıklı bir hücreyi gösterin: "Busbar'ların dışındaki bu ince koyu çizgi çatlak, şu koyu alan da çatlağın kopardığı bölge."

---

## 6. Dosya sırası: modül ipucu (6. bölüm)

### Ne yapıyoruz
Veri seti hangi hücrenin hangi modülden geldiğini **söylemiyor**. Ama dosyaların sırasında bir ipucu arıyoruz.

### Kod
```python
bloklar, onceki, n = [], meta.tip[0], 0
for t in meta.tip:                         # dosyaları sırayla gez
    if t == onceki: n += 1                 # aynı tip devam ediyorsa say
    else: bloklar.append((onceki, n)); onceki, n = t, 1    # tip değişti: bloğu kaydet
```

### Çıktı
`10 ardışık blok: [('mono', 60), ('poly', 300), ('mono', 180), ('poly', 360), ('mono', 714), ...]`

- Tip 2.624 dosya boyunca yalnızca **10 kez** değişiyor ve blok boyları çoğunlukla **60'ın katı**. Bir modülde 60 hücre var.
- **Sonuç:** Hücreler modül sırasıyla dizilmiş; komşu dosyalar büyük ihtimalle aynı modülden.

### Neden önemli
Aynı modüldeki hücreler aynı üretim koşullarından gelir, birbirine benzer. Biri eğitimde, komşusu testte olursa model "o modülü" tanıyarak avantaj kazanabilir. Bu bilgiyi B bölmesinde kullandık (bölüm 10).

---

## 7. İkiz hücre denetimi (7. bölüm; grafik 03 ve 04): ana bulgumuz

### Fikir
Poli hücrelerin tane dokusu **parmak izi gibi** her hücreye özgüdür. Ama aynı silisyum külçesinden art arda kesilen iki dilimin (wafer) dokusu neredeyse **aynıdır**. Biz bunlara **ikiz** dedik. İkizlerden biri eğitimde, diğeri testte olursa model testte aslında daha önce gördüğü bir görüntüyle karşılaşır. Buna **veri sızıntısı** (data leakage) denir; ders PDF'inde "görüntü verisinde yakın kopyalar farklı kümelere düşmesin" kuralı var.

### Kod, satır satır
```python
def doku_ozniteligi(img):
    a = np.asarray(Image.fromarray(img).resize((150, 150)), dtype=np.float32)[15:-15, 15:-15]
    a = a - a.mean(1, keepdims=True) - a.mean(0, keepdims=True) + a.mean()
    v = a.ravel()
    return (v - v.mean()) / (v.std() + 1e-6)
```
1. **`resize((150,150))`:** Görüntüyü yarıya küçült. Hesap 4 kat hızlanır; doku hâlâ görünür.
2. **`[15:-15, 15:-15]`:** Kenarlardan 15 piksel kırp. Hücre kenarları ve köşeleri (koyu kesik köşeler) karşılaştırmayı bozmasın.
3. **Satır ve sütun ortalamasını çıkar:**
   - `a.mean(1)`: her satırın ortalaması. Busbar gibi **yatay** çizgiler bir satırı boydan boya koyulaştırır; satır ortalamasını çıkarınca yatay çizgiler silinir.
   - `a.mean(0)`: her sütunun ortalaması. **Dikey** parmak çizgileri silinir.
   - `+ a.mean()`: genel ortalamayı iki kez çıkardığımız için bir kez geri ekliyoruz.
   - **Sonuç:** Bütün hücrelerde ortak olan çizgiler gider, geriye **hücreye özgü tane dokusu** kalır. Bunu yapmasaydık her hücre busbar'lar yüzünden birbirine benzerdi.
4. **`ravel()`:** 120×120'lik tabloyu 14.400 elemanlı tek bir vektöre aç.
5. **Standartlaştır** (`(v − ort) / std`): Ortalama 0, std 1. Böylece parlaklık ve kontrast farkları da gider; sadece desen kalır. `1e-6`, sıfıra bölmeyi önlemek için.

```python
poli = meta.index[meta.tip == 'poly']            # 1.550 poli hücre
F = np.stack([doku_ozniteligi(goruntuler[i]) for i in poli])    # 1.550 × 14.400
K = F @ F.T / F.shape[1]                          # 1.550 × 1.550 korelasyon matrisi
np.fill_diagonal(K, -1)                           # hücrenin kendisiyle benzerliğini yok say
en_benzer = K.max(1)                              # her hücrenin en benzer eşiyle korelasyonu
```
- **`F @ F.T / n`:** Vektörler standartlaştırıldığı için iki vektörün iç çarpımının n'e bölümü, tam olarak **Pearson korelasyonu**. Tek bir matris çarpımıyla 1,2 milyon çiftin korelasyonu birden hesaplanıyor.
- **Korelasyon:** +1 birebir aynı desen, 0 ilgisiz, −1 ters desen.

### Grafik 03'ü okuma (histogram)
- **Gri:** 20.000 rastgele çiftin korelasyonu. 0 etrafında toplanıyor; rastgele iki hücre benzemiyor.
- **Turuncu:** Her hücrenin **en benzer** eşiyle korelasyonu. **İki tepeli:** çoğunun en benzeri bile 0,3–0,5'te kalıyor, ama ayrı bir grup 0,9'un üstünde. O ikinci tepe ikizler.
- **Kırmızı kesikli çizgi (0,9):** İkiz eşiği. İki tepenin arasındaki boşluktan seçildi.

### İkiz grupları (birleşim-bul / union-find)
```python
m = K[ust] >= ESIK                    # 0,9'u geçen çiftler
...
def bul(x): ...                       # bir hücrenin grubunun "kökünü" bulur
for a_, b_ in zip(ci, cj): ebeveyn[bul(a_)] = bul(b_)    # ikiz çiftlerini aynı gruba bağla
```
A, B'nin ikizi ve B, C'nin ikizi ise A, B, C aynı gruba girmeli. Birleşim-bul algoritması, ikiz zincirleriyle birbirine bağlı hücreleri tek bir grupta topluyor.

### Sonuçlar

| ölçüm | değer |
|---|---|
| ikiz çifti | **572** |
| 1–3 dosya arayla | 257 (art arda kesilen dilimler) |
| tam 542 dosya arayla | 47 (aynı modül sırasının veri setinde tekrar etmesi ya da aynı külçeden ikinci bir modül; kesin nedenini bilmiyoruz) |
| diğer | 268 |
| ikizi olan poli hücre | **440 / 1.550 (%28,4)** |
| ikiz grubu | 147 |
| ikizlerin aynı etiketi taşıma oranı | %88,6 |

- **Neden %11'inde etiket farklı?** Çatlak üretimden sonra (lehimleme, taşıma) oluşur. Aynı külçeden gelen iki dilimin dokusu aynıdır ama biri çatlayıp diğeri sağlam kalabilir.

### Grafik 04
İlk üç satır ikiz çiftler (korelasyon ~0,9+): dokular gözle de aynı. Son satır rastgele bir çift: açıkça farklı.

### Sınırlılıklar (dürüstçe söyleyin)
- **0,9 eşiği sezgisel:** Histogramdaki iki tepe arasından seçildi; biraz farklı bir eşik ikiz sayısını değiştirir.
- **Mono hücrelerde bu yöntem çalışmaz:** Mono yüzey düz, parmak izi gibi doku yok. Mono için komşu dosyaları birlikte tutarak önlem aldık (bölüm 10).

### Hoca sorarsa
- **"İkizleri nasıl buldunuz?"** → "Busbar ve parmak çizgilerini satır/sütun ortalamasını çıkararak sildik; geriye kalan tane dokusunu standartlaştırıp bütün poli çiftlerinin Pearson korelasyonunu hesapladık. Korelasyonu 0,9'u geçen çiftleri ikiz saydık."
- **"Neden 0,9?"** → "Her hücrenin en benzer eşinin dağılımı iki tepeli; 0,9 iki tepenin arasında. Sezgisel bir eşik, bunu sınırlılık olarak belirttik."
- **"Neden satır/sütun ortalaması çıkardınız?"** → "Busbar ve parmak çizgileri her hücrede aynı yerde. Çıkarmasaydık bütün hücreler bu çizgiler yüzünden birbirine benzerdi ve ikiz ayırt edilemezdi."
- **"Neden korelasyon, neden piksel farkı değil?"** → "Korelasyon parlaklık ve kontrast farkından etkilenmiyor; sadece desene bakıyor. İki ikiz farklı parlaklıkta çekilmiş olabilir."
- **"Bu neden sorun?"** → "İkizlerden biri eğitimde, diğeri testteyse model testte neredeyse aynı görüntüyü önceden görmüş olur; skor gerçek başarıyı değil ezberi ölçer. Bu bir veri sızıntısı."

---

## 8. Orijinal bölme ne kadar sızdırıyor? (8. bölüm)

### Kod
```python
katman = (meta.sinif4.astype(str) + '_' + meta.tip)       # ör. "3_poly": katmanlama anahtarı
for s in range(20):                                        # 20 farklı rastgele bölme
    _, te = train_test_split(np.arange(N), test_size=0.25, stratify=katman, random_state=s)
    oranlar.append(ikiz_sizintisi(maske))
```
- **`train_test_split(..., stratify=katman)`:** Orijinal makaledeki gibi %75 eğitim / %25 test, **katmanlı** (stratified): her etiket × tip grubu iki kümede aynı oranda.
- **`ikiz_sizintisi()`:** Testteki poli hücrelerden kaçının ikizi eğitimde kalmış, onu sayıyor.

### Sonuç
**%24,0 (std 1,8, 20 tekrar):** Literatürdeki standart bölmede poli test hücrelerinin yaklaşık **dörtte biri** için model eğitimde neredeyse aynı görüntüyü görmüş oluyor.

### Hoca sorarsa
- **"Bu sızıntı skorları ne kadar etkiliyor?"** → "Basit, benzerliğe dayanan modelleri etkiliyor: KNN'in CV F1'i sızıntısız bölmede 0,62'den 0,53'e düştü (NB02). Güçlü modelimizin test skorunda ise A ve B arasında tutarlı bir şişme görmedik (NB05). Yani sızıntı gerçek, ama güçlü model ezberlemeye ihtiyaç duymadan da başarılı."

---

## 9. Kümeleme: etiket olmadan yapı var mı? (9. bölüm; grafik 05)

### Ne yapıyoruz
**Denetimsiz öğrenme** (unsupervised; dersin 10. haftası): Etiketleri hiç kullanmadan görüntüleri gruplasak, gruplar kusurla mı yoksa hücre tipiyle mi örtüşür?

### Kod
```python
X64 = [görüntüyü 64×64'e küçült ve vektöre aç]               # 2.624 × 4.096
Z = PCA(50).fit_transform(StandardScaler().fit_transform(X64))   # 50 boyuta indir
for k in range(2, 7):
    km = KMeans(k, n_init=10, random_state=42).fit(Z)
    silhouette_score(Z, km.labels_)                 # kümeler ne kadar iyi ayrılmış
    adjusted_rand_score(y05, km.labels_)            # kümeler kusur etiketiyle ne kadar örtüşüyor
```
- **StandardScaler:** Her pikseli ortalama 0, std 1 yapar; bütün pikseller eşit ağırlıkta olur.
- **PCA (Temel Bileşen Analizi):** 4.096 boyutu, verinin en çok değiştiği 50 yöne indirir. Gürültüyü azaltır, k-means'i hızlandırır.
- **k-means:** Veriyi k gruba ayırır; her nokta en yakın grup merkezine atanır, merkezler güncellenir, bu tekrarlanır. `n_init=10`: 10 farklı başlangıç dener, en iyisini seçer.
- **Silhouette:** Her noktanın kendi kümesine ne kadar yakın, diğer kümelere ne kadar uzak olduğu. −1 ile 1 arası; yüksek daha iyi.
- **ARI (Adjusted Rand Index):** İki gruplamanın ne kadar örtüştüğü. 0 rastgele, 1 birebir aynı.

### Sonuçlar
| k | silhouette | ARI (kusur) | ARI (mono/poli) |
|---|---|---|---|
| **2** | **0,406** | **0,219** | −0,005 |
| 3 | 0,262 | 0,102 | −0,001 |
| 6 | 0,164 | 0,066 | 0,000 |

- En iyi ayrım k = 2'de. "Kusur ağırlıklı" küme kusurlu hücrelerin **%56'sını** topluyor; o kümede kusurlu oranı %59,6, diğerinde %19,4.
- Hücre tipiyle örtüşme sıfır (ARI ≈ 0).
- **Yorum:** Görüntülerdeki en baskın yapı tip değil, kusurlu hücrelerdeki **büyük koyu alanlar**. Ama ARI 0,22'de kalıyor: ince çatlakları etiketsiz bulmak mümkün değil → **denetimli öğrenmeye** ihtiyaç var. NB02'ye geçişin gerekçesi bu.

### Grafik 05'i okuma
Üç panel aynı noktaları (her görüntü bir nokta, PCA'nın ilk iki boyutu) farklı renklerle gösteriyor: k-means kümeleri, gerçek etiketler, hücre tipi. Sol ve orta panel kısmen benziyor (kusur), sağ panel ise kümelerle ilgisiz (tip).

### Önemli bir ayrıntı
Burada StandardScaler ve PCA **bütün veriye** uygulandı. Bu bir sızıntı mı? Hayır, çünkü burada hiçbir modeli değerlendirmiyoruz, etiket de kullanmıyoruz; yalnızca keşif yapıyoruz. Değerlendirilen bütün modellerde (NB02–05) ölçekleme ve PCA **her CV katında yalnızca eğitim kısmına** uygulandı (Pipeline içinde).

### Hoca sorarsa
- **"Neden k-means yaptınız?"** → "Dersin denetimsiz öğrenme konusunu uygulamak ve verinin doğal yapısını görmek için. Kümeler kusurla kısmen örtüştü (ARI 0,22) ama yetersiz; bu, denetimli öğrenme gerektiğini gösterdi."
- **"PCA'yı bütün veriye uygulamak sızıntı değil mi?"** → "Bu analizde model değerlendirmediğimiz ve etiket kullanmadığımız için değil. Değerlendirdiğimiz modellerde dönüşümler her katta yalnız eğitime fit edildi."

---

## 10. Bölme dosyaları: A ve B protokolleri (10. bölüm)

### İki protokol
| | **Protokol A (literatür)** | **Protokol B (sızıntısız)** |
|---|---|---|
| Test | %25, katmanlı, **rastgele** | %25, katmanlı, **grup bazlı** |
| Grup | Her hücre tek başına | 10'luk ardışık dosya blokları + ikiz grupları |
| Model seçimi (CV) | 5 katlı katmanlı CV | 5 katlı **grup bazlı** CV |
| Derin modellerde doğrulama | Eğitimin %15'i | Eğitimin ~%14'ü, grup bazlı |
| Kullanım | Orijinal makaleyle kıyas | **Bütün kararlar burada** |

### B'nin grupları nasıl kuruldu (kod)
```python
for i in range(N):
    if i % 10: ata[kok(i)] = kok(i - 1)       # her 10'luk dosya bloğunu tek gruba bağla
for g, uyeler in ...ikiz_grubu...:            # ikiz gruplarını da birleştir
    for u in uyeler[1:]: ata[kok(u)] = kok(uyeler[0])
grup_B = [kok(i) for i in range(N)]           # sonuç: 200 grup, en büyüğü 220 hücre (%8,4)
```
- **10'luk bloklar:** Komşu dosyalar büyük ihtimalle aynı modülden ve mono ikizleri dokuyla bulamıyoruz. Komşuları birlikte tutmak, mono için alınan önlem.
- **İkiz grupları:** 542 dosya arayla olanlar gibi uzaktaki ikizler de aynı gruba giriyor.
- **Neden 60'lık (modül boyu) blok değil?** Denedik: ikiz bağlantılarıyla birleşince verinin %25'i tek bir gruba düşüyor ve dengeli bir bölme imkânsızlaşıyor. 10'luk bloklar hem güvenli hem dengeli.

### Bölmeyi yapan kod
```python
# A:
egit, test = train_test_split(hepsi, test_size=0.25, stratify=katman, random_state=42)
cv = StratifiedKFold(5, shuffle=True, random_state=42).split(egit, katman[egit])
# B:
egit, test = next(StratifiedGroupKFold(4, shuffle=True, random_state=42).split(hepsi, katman, grup))
cv = StratifiedGroupKFold(5, ...).split(egit, katman[egit], grup[egit])
```
- **StratifiedGroupKFold(4):** Veriyi 4 parçaya böler; **bir grup asla iki parçaya bölünmez** ve her parçada etiket × tip oranları korunur. İlk parçayı test (≈%25), kalan üçünü eğitim olarak alıyoruz.
- Aynı mantıkla eğitimin içinde 5 katlı CV ve doğrulama alt kümesi (7'de 1 ≈ %14) oluşturuluyor.
- Sonuç `splits/bolme_A.csv` ve `splits/bolme_B.csv` dosyalarına yazılıyor ve **projenin sonuna kadar değişmiyor** (dondurulmuş bölmeler). Bütün notebook'lar aynı dosyaları okuyor; böylece bütün modeller aynı sınavı oluyor.

### Kontroller (bölmeler dosyadan geri okunarak doğrulanıyor)
| kontrol | A | B |
|---|---|---|
| eğitim / test | 1.968 / 656 | 1.964 / 660 |
| test oranı | %25,0 | %25,2 |
| kusurlu oranı eğitim / test | %31,3 / %31,2 | %31,1 / %31,8 |
| mono oranı eğitim / test | %41,0 / %40,9 | %41,2 / %40,0 |
| eğitim–test ortak grup | tanımsız | **0** |
| ikizi eğitimde kalan poli test hücresi | **%23,2** | **%0** |
| CV katları arası ortak grup | tanımsız | **0** |
| doğrulama alt kümesi | 296 | 270 |

Kodda ayrıca `assert` satırları var: B'de eğitim–test ve CV katları arasında ortak grup **sıfır değilse kod hata verip duruyor.** Yani bölmenin sızıntısız olduğu otomatik olarak garanti ediliyor.

### Test kümesinin kuralı
Test kümesi burada oluşturuldu ve **kilitlendi**. NB02–NB04'teki hiçbir seçim test skoruna bakılarak yapılmadı; test yalnızca NB05'te **bir kez** açıldı.

### Hoca sorarsa
- **"Veriyi nasıl ayırdınız?"** → "%75 eğitim, %25 test, etiket ve hücre tipine göre katmanlı. Sızıntısız protokolde grup bazlı: ikiz hücreler ve komşu dosyalar hep aynı tarafta. Eğitim içinde model seçimi için 5 katlı grup bazlı çapraz doğrulama yaptık."
- **"Test kümesine kaç kez baktınız?"** → "Bir kez, en sonda. Bütün seçimler CV ya da doğrulama kümesiyle yapıldı."
- **"Neden iki protokol?"** → "A, orijinal makaleyle kıyaslayabilmek için onların bölme yöntemi. B bizim önerdiğimiz sızıntısız bölme; bütün kararları B'de verdik."
- **"Stratified ne demek?"** → "Katmanlı: her alt kümede sınıf oranlarının (bizde etiket × tip) bütün verideki oranla aynı tutulması. Böylece test kümesi verinin küçük bir kopyası gibi olur."
- **"Group k-fold ne demek?"** → "Aynı gruptaki örneklerin hep aynı katta kalması. Bizde gruplar ikiz hücreler ve komşu dosyalar."
- **"Neden %25 test, sizin örneğinizdeki gibi %20 değil?"** → "Orijinal makale %25 kullanmış; karşılaştırılabilir olmak için aynısını kullandık."

---

## 11. Sunumda bu bölümü 1 dakikada anlatmak

> "Veri setimiz ELPV: 2.624 elektrolüminesans hücre görüntüsü. Uzman etiketlerini 0,5 eşiğiyle ikiye ayırdık; hücrelerin %31'i kusurlu. Bu dengesizlik yüzünden her şeye sağlam diyen bir model bile %69 alıyor, ama hiç çatlak bulamıyor; o yüzden ana ölçümüz kusurlu sınıfın F1'i. Veriyi incelerken bir sorun bulduk: poli hücrelerin %28'inin neredeyse aynı dokulu bir ikizi var. Orijinal makalenin rastgele bölmesinde poli test hücrelerinin dörtte biri ikizini eğitimde buluyor; bu bir veri sızıntısı. Bu yüzden ikizleri ve komşu dosyaları aynı tarafta tutan grup bazlı bir bölme kurduk ve bütün kararları bu sızıntısız bölmede verdik. Test kümesini en baştan kilitledik ve yalnızca en sonda bir kez açtık."

---

## 12. Terim sözlüğü (bu bölüm)

| Terim | Basit anlamı | Bizde |
|---|---|---|
| Denetimli öğrenme (supervised) | Etiketli örneklerden öğrenme | Uzman etiketli görüntüler |
| Denetimsiz öğrenme (unsupervised) | Etiketsiz yapı bulma | k-means (bölüm 9) |
| İkili sınıflandırma (binary classification) | İki sınıftan birini seçme | Kusurlu / sağlam |
| Sınıf dengesizliği (class imbalance) | Sınıflardan birinin az olması | %31 kusurlu |
| Baseline | Karşılaştırma çıtası | Çoğunluk sınıfı: %68,7 accuracy, recall 0 |
| Seed / tekrarlanabilirlik | Rastgeleliği sabitleme | 42 (ve 43, 44) |
| Veri sızıntısı (data leakage) | Test bilgisinin eğitime karışması | İkiz hücreler |
| Yakın kopya (near-duplicate) | Neredeyse aynı örnek | Korelasyonu ≥ 0,9 olan ikiz çiftler |
| Pearson korelasyonu | İki desenin benzerliği (−1…1) | Doku benzerliği |
| Katmanlı bölme (stratified split) | Sınıf oranlarını koruyarak bölme | Etiket × tip katmanları |
| Grup bazlı bölme (group k-fold) | Aynı grubu ayırmadan bölme | İkiz + komşu dosya grupları |
| Hold-out test kümesi | Ayrılıp kilitlenen sınav verisi | %25, bir kez açıldı |
| Çapraz doğrulama (cross-validation) | Eğitimi k parçaya bölüp sırayla doğrulama | 5 kat, yalnız eğitim içinde |
| PCA | Boyut indirgeme | 4.096 → 50 |
| k-means | Etiketsiz kümeleme | k = 2–6 |
| Silhouette / ARI | Küme kalitesi / etiketle örtüşme | 0,41 / 0,22 |
| Karışıklık matrisi | TP, TN, FP, FN tablosu | Bütün değerlendirmelerde |
| Accuracy, precision, recall, F1 | Başarı ölçüleri | Bölüm 4'teki tablo |

---

## 13. Hocanın sorabileceği sorular (toplu liste)

1. Veri setiniz ne, nereden, lisansı ne? → bölüm 2
2. Girdi ne, çıktı ne, problem türü ne? → bölüm 2
3. Etiketleri nasıl oluşturdunuz, belirsiz etiketleri ne yaptınız? → bölüm 3
4. Veri dengeli mi, bunu nasıl ele aldınız? → bölüm 4 (ve NB04'te sınıf ağırlığı)
5. Baseline'ınız ne? → bölüm 4
6. Neden accuracy yetmez, neden F1, neden macro-F1 değil? → bölüm 4
7. Precision ile recall farkı ne? → bölüm 4
8. Görüntüde kusur nasıl görünüyor, busbar ne? → bölüm 5
9. Veri sızıntısı nedir, sizde nerede vardı? → bölüm 7
10. İkizleri nasıl buldunuz, neden 0,9, neden korelasyon? → bölüm 7
11. Mono hücrelerde ikizleri nasıl ele aldınız? → bölüm 7 ve 10
12. Orijinal bölme ne kadar sızdırıyor? → bölüm 8
13. Sızıntı sonuçları ne kadar etkiledi? → bölüm 8 (NB02 KNN, NB05 A/B)
14. k-means'ten ne öğrendiniz? PCA'yı bütün veriye uygulamak sızıntı değil mi? → bölüm 9
15. Veriyi nasıl ayırdınız, stratified ve group ne demek? → bölüm 10
16. Test kümesine kaç kez baktınız? → bölüm 10
17. Neden iki protokol, neden %25 test? → bölüm 10
18. Seed ne işe yarıyor, sonuçlar tekrarlanabilir mi? → bölüm 1
