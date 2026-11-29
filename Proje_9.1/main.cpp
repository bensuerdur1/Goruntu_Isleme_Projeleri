/*1. RGB (Red, Green, Blue)
Donanım (kamera sensörleri ve ekranlar) için standart renk uzayıdır. Renkler, kırmızı, yeşil ve mavi ışığın farklı yoğunluklarda toplanmasıyla elde edilir (Toplamsal / Additive).

Avantajları: Bilgisayar grafikleri ve monitörler için evrensel standarttır. Donanımdan doğrudan bu formatta veri alınır, ekstra dönüşüm maliyeti gerektirmez.

Dezavantajları: Kanallar birbiriyle yüksek oranda ilişkilidir (korelasyon). Ortamdaki ışık şiddeti değiştiğinde her üç kanalın (R, G ve B) değeri aynı anda ve drastik olarak değişir. İnsan gözünün renk algılayış biçimine uygun değildir.

Kullanım Alanları: Görüntülerin ekranda gösterilmesi ve donanıma aktarılması. (Görüntü işleme algoritmalarında hesaplama yapmak için genellikle tercih edilmez).

2. HSV (Hue, Saturation, Value) / HSL
Rengi (Hue), doygunluğu (Saturation) ve parlaklığı (Value/Lightness) birbirinden ayıran, insan algısına en yakın renk uzayıdır.

Avantajları: Renk (krominans) ve parlaklık (lüminans) bilgisi birbirinden tamamen ayrılmıştır. "Kırmızı bir topu" takip etmek istediğinde, odanın ışığı azalsa bile 'Hue' değeri sabit kalır, sadece 'Value' değeri düşer. Işık değişimlerine karşı son derece dayanıklıdır (robust).

Dezavantajları: RGB'den HSV'ye dönüşüm doğrusal olmayan (non-linear) matematiksel işlemler gerektirir. Parlaklık (V) sıfıra yaklaştığında (siyah) veya doygunluk (S) sıfıra yaklaştığında (beyaz/gri), Hue (Renk) değeri anlamsızlaşır (singularity problemi).

Kullanım Alanları: Nesne takibi (object tracking), renk filtreleme (color thresholding), Chroma-Key (yeşil perde/arka plan silme) işlemleri ve trafik işareti tespiti.

3. YUV / YCbCr
Lüminans (Y - Parlaklık) ve Krominans (U/Cb ve V/Cr - Renk) bileşenlerini ayıran renk uzayıdır.

Avantajları: İnsan gözü parlaklık değişimlerine (Y) renk değişimlerine (U, V) olduğundan çok daha duyarlıdır. Bu uzay, renk kanallarının (U ve V) boyutunu kaliteden ödün vermeden yarı yarıya küçültmeye (Chroma Subsampling) olanak tanır.

Dezavantajları: Kanallardaki renk temsili insan zihni için sezgisel değildir (bir rengin YUV değerini tahmin etmek zordur).

Kullanım Alanları: Video sıkıştırma algoritmaları (JPEG, MPEG), televizyon yayıncılığı ve telekomünikasyon (bant genişliği tasarrufu gerektiren her yer).

4. CIE Lab (CIELAB)*
İnsan algısına en uygun (perceptually uniform) olacak şekilde uluslararası standartlarda matematiksel olarak modellenmiş cihaz bağımsız bir renk uzayıdır. L (Lightness), a (Yeşil-Kırmızı ekseni) ve b (Mavi-Sarı ekseni) bileşenlerinden oluşur.

Avantajları: Cihazdan bağımsızdır; bir kameranın veya monitörün renk profilinden etkilenmez. Bu uzayda iki renk noktası arasındaki matematiksel Öklid uzaklığı, insan gözünün algıladığı renk farkına (Delta E) birebir eşittir.

Dezavantajları: Dönüşüm matematiği çok ağırdır (küpkök hesaplamaları ve kayan noktalı - floating point matris çarpımları içerir). Gerçek zamanlı (real-time) video işlemede işlemciyi (CPU/GPU) yorar.

Kullanım Alanları: Medikal görüntüleme (örn: diş hekimliğinde renk eşleştirme), endüstriyel boya/kumaş kalite kontrolü, matbaa ve basım sanayisi (kesin renk doğruluğu gereken yerler).

5. Grayscale (Gri Tonlama)
Renk bilgisinin tamamen atılıp sadece ışık şiddetinin (parlaklığın) 8-bit (0-255) tek bir kanalda tutulduğu uzaydır.

Avantajları: Veri boyutunu ve bellek kullanımını 3'te 1 oranında azaltır. Matris işlemleri 3 boyutlu derinlik yerine 1 boyutlu düzlemde yapıldığı için algoritmalar 3 kat daha hızlı çalışır.

Dezavantajları: Spektral (renk) bilgisinin tamamen kaybolması. (Örneğin, kırmızı bir elma ile yeşil bir elma aynı gri tonuna dönüşebilir).

Kullanım Alanları: Canny veya Sobel ile kenar tespiti (Edge Detection), Hough dönüşümü, Haar Cascade ile yüz tanıma, OCR (Optik Karakter Tanıma) ve morfolojik işlemler (yapısal desen aranan, rengin önemsiz olduğu tüm problemler).*/