# Canny kenar bulma algoritmasının adımları ve açıklamaları:

1-Gauss Filtresi(Gürültü Bastırma):
Kenar bulma algoritmaları (canny) türev alarak çalışır ve türevde ani değişimlere karşı aşırı hassastır. Görüntüye Gauss Filtresi uygulanarak görüntü yumuşatılır ve ufak gürültüler giderilir. Bu sayede türev işlemi uygulanırken sahte kenar oluşumu engellenir.

2-Sobel Filtresi(Gradyan Hesaplama):
Yatay ve dikey Sobel Filtreleri kullanılarak her bir pikselin kenar şiddeti (büyüklüğü) ve kenarın yönü (açısı) hesaplanır.

3-Non-maximum Supression (İnceltme):
Kalın ve bulanık kenar çizgilerini tek piksel inceliğine düşürmek için, her piksel kendi açısındaki komşularıyla kıyaslanır. Eğer tepe noktası (lokal maksimum) değilse değeri sıfırlanır.

4-Hysteresis Thresholding (Çift Eşikleme):
Biri yüksek ve biri düşük olmak üzere iki eşik belirlenir. Yüksek eşiği geçenler kesin kenar kabul edilir. Düşük eşiği geçenler zayıf kenar kabul edilir ancak kesin kenara temas edenler korunur, etmeyenler silinir.
