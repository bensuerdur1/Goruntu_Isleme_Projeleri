# Eşik Hassasiyeti ve Şablon Kaynağı Analizi (`konveyor_zor.mp4`)

## 1. Görsel Çıktı: Konveyör Şablonu vs. Fikstür Şablonu
![Şablon Karşılaştırması](output_images/1_sablon_karsilastirma.jpg)

---

## 2. `konveyor_zor.mp4` Üzerinde Eşik Analizi (`0.50` – `0.90`)

`konveyor_zor.mp4` videosunda `x = 480` sayım çizgisinden geçen toplam **21** nesnenin **14** tanesi hedef parça (`hedef`), **4** tanesi kare pul (`square`) ve **3** tanesi altıgen somundur (`hex`). Eşik değeri `0.50` ile `0.90` arasında `0.05` adımlarla değiştirildiğinde elde edilen sayım sonuçları şöyledir:

| Eşik Değeri | Toplam Sayım | Yakalanan Hedef (`/14`) | Kaçan Hedef | Yanlış Sayılan Kare Pul (`/4`) | Yanlış Sayılan Somun (`/3`) | Durum Değerlendirmesi |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`0.50`** | 21 | 14 / 14 | 0 | **4 / 4** | **3 / 3** | Tüm nesneler (kare pul + somun dahil) sayılıyor |
| **`0.55`** | 21 | 14 / 14 | 0 | **4 / 4** | **3 / 3** | Somunların yanlışlıkla sayıldığı üst sınır |
| **`0.60`** | 18 | 14 / 14 | 0 | **4 / 4** | 0 / 3 | Somunlar eleniyor, kare pullar hâlâ sayılıyor |
| **`0.65`** | 18 | 14 / 14 | 0 | **4 / 4** | 0 / 3 | Kare pullar yanlışlıkla sayılıyor |
| **`0.70`** | 18 | 14 / 14 | 0 | **4 / 4** | 0 / 3 | Kare pulların yanlışlıkla sayıldığı üst sınır |
| **`0.75`** | **14** | **14 / 14** | **0** | **0 / 4** | **0 / 3** | **Optimum çalışma aralığı başlangıcı (%100 isabet)** |
| **`0.80`** | **14** | **14 / 14** | **0** | **0 / 4** | **0 / 3** | **Optimum çalışma aralığı (%100 isabet)** |
| **`0.85`** | **14** | **14 / 14** | **0** | **0 / 4** | **0 / 3** | **Optimum çalışma aralığı üst sınırı (%100 isabet)** |
| **`0.90`** | 10 | 10 / 14 | **4** | 0 / 4 | 0 / 3 | **Hedef parçaların kaçmaya başladığı eşik** |

### Kritik Eşik Noktaları
* **Hedef parçaların kaçmaya başladığı eşik (`0.90`):** Eşik `0.90` seviyesine çıkarıldığında video boyunca hareket kaynaklı hafif gürültü ve parlaklık değişimi nedeniyle korelasyonu `0.85–0.89` bandında kalan **4 hedef parça** kaçırılır (`10 / 14`).
* **Kare pulların (`square`) yanlışlıkla sayılmaya başladığı eşik (`<= 0.70`):** Kare pulun dış çerçevesi hedef şablonun dış sınırlarıyla kısmen örtüştüğü için `0.70` ve altındaki eşiklerde **4 kare pulun tamamı** hedef parça gibi sayılır; `0.75` eşiğinde elenirler.
* **Somunların (`hex`) yanlışlıkla sayılmaya başladığı eşik (`<= 0.55`):** Altıgen geometri şablondan daha farklı olduğu için daha düşük korelasyon üretir; yalnızca eşik `0.55` ve altına düşürüldüğünde **3 somunun tamamı** yanlışlıkla sayılır.
* **İdeal Karar Bandı:** Bu sahne için hatasız çalışma aralığı **`0.75 – 0.85`** bandıdır.

---

## 3. Fikstür Şablonunun (`sablon_parca.png`) Videoda Denenmesi ve Şablonun Arandığı Sahneden Kırpılmasının Önemi

### Deney Sonucu
Fikstür görüntüsünden kırpılmış olan `sablon_parca.png` şablonu `konveyor_zor.mp4` videosunda denendiğinde:
* **Video Boyunca Maksimum `TM_CCOEFF_NORMED` Skoru:** `0.750`
* **`Eşik = 0.72` ile Sayılan Parça Sayısı:** **`5`** (Beklenen hedef parça sayısı: **`14`** — **9 hedef parça kaçırıldı**)

### Şablon Neden Arandığı Sahneden Kırpılmalıdır?
Klasik şablon eşleştirme (*Template Matching*) yöntemleri doğrudan piksel yoğunluğu ve uzamsal matris örtüşmesi üzerinden korelasyon hesaplar. Farklı bir sahneden (örneğin sabit fikstür düzeneğinden) alınan bir şablonun hedef videoda başarısız olmasının dört temel nedeni vardır:

1. **Ölçek / Boyut Uyumsuzluğu (*Scale Sensitivity*):** `cv::matchTemplate` ölçek değişimine karşı değişmez (*scale-invariant*) değildir. Fikstür kamerası ile konveyör kamerası arasındaki mesafe veya çözünürlük farkı parçanın piksel boyutunu değiştirdiği için şablon ile sahnedeki nesne üst üste tam oturmaz.
2. **Arka Plan ve Kenar Geçişi Farkı:** Şablon kırpılırken nesnenin çevresinde ince bir kenar payı (*margin*) bulunur. Fikstür cebinin koyu/metalik arka planı ile hareketli konveyör bandının yüzey dokusu farklı olduğundan, pencere ortalaması ve varyansı değişerek korelasyon skorunu düşürür.
3. **Aydınlatma, Gölge ve Kontrast Farkları:** Farklı kurulumlardaki ışık açısı, yansıma ve gölge dağılımı nesne üzerindeki parlaklık gradyanlarını değiştirir; bu da piksel bazlı iç çarpım değerini zayıflatır.
4. **Perspektif ve Konumlanma Açısı:** Kamera bakış açısındaki küçük eğimler veya nesnenin bant üzerindeki duruş farklılıkları geometrik kaymaya yol açarak korelasyon tepe değerini eşik altına çeker.

---

## 4. Gerçek Terminal Çıktısı

```text
=========================================================================================================
1. KONVEYOR_ZOR.MP4 UZERINDE ESIK ANALIZI (0.50 - 0.90)
JSON Referans -> Hedef: 14 | Kare Pul (square): 4 | Somun (hex): 3 | Toplam Cizgi Gecisi: 21
=========================================================================================================
Esik     | Toplam Sayim  | Hedef (/14)     | Kacan Hedef   | Kare Pul (/4)    | Somun (/3)    | Ekstra FP
---------------------------------------------------------------------------------------------------------
0.50     | 21            | 14 / 14         | 0             | 4 / 4            | 3 / 3         | 0
0.55     | 21            | 14 / 14         | 0             | 4 / 4            | 3 / 3         | 0
0.60     | 18            | 14 / 14         | 0             | 4 / 4            | 0 / 3         | 0
0.65     | 18            | 14 / 14         | 0             | 4 / 4            | 0 / 3         | 0
0.70     | 18            | 14 / 14         | 0             | 4 / 4            | 0 / 3         | 0
0.75     | 14            | 14 / 14         | 0             | 0 / 4            | 0 / 3         | 0
0.80     | 14            | 14 / 14         | 0             | 0 / 4            | 0 / 3         | 0
0.85     | 14            | 14 / 14         | 0             | 0 / 4            | 0 / 3         | 0
0.90     | 10            | 10 / 14         | 4             | 0 / 4            | 0 / 3         | 0
=========================================================================================================
-> Hedef parcalarin kacmaya basladigi esik          : 0.90
-> Kare pullarin (square) yanlislikla sayildigi esik: <= 0.70
-> Somunlarin (hex) yanlislikla sayildigi esik      : <= 0.55
=========================================================================================================

=========================================================================================================
2. FIKSTUR SABLONU (sablon_parca.png) KONVEYOR VİDEOSU DENEY SONUCU
=========================================================================================================
Video Boyunca Maksimum TM_CCOEFF_NORMED Skoru : 0.750
Esik = 0.72 ile Sayilan Parca Sayisi          : 5 (Beklenen Hedef: 14)
Karsilastirma gorseli output_images/1_sablon_karsilastirma.jpg olarak kaydedildi.
=========================================================================================================