# Manuel SGBM / SGBC (Semi-Global Block Matching) ve Smoothness Parametresi Analizi

## 1. Amaç ve Algoritma Mimarisi (Objective & Methodology)
Bu çalışmada OpenCV'nin hazır stereo fonksiyonları kullanılmadan, Hirschmüller'in **Semi-Global Matching (SGBM / SGBC)** yaklaşımı sıfırdan C++ ile gerçeklenmiştir. Yerel blok eşleştirmenin (*Local Block Matching*) dokusuz yüzeylerde ürettiği gürültüyü gidermek amacıyla 4 aşamalı bir mimari kurulmuştur:

1. **Başlangıç Maliyet Hacmi (*3D Cost Volume* — $C(y, x, d)$):** Her piksel ve her aday yatay kayma (*disparity*) değeri için $5 \times 5$ pencere boyutunda **SAD (*Sum of Absolute Differences*)** maliyeti hesaplanır.
2. **8 Yönlü Dinamik Programlama Yol Birleştirme (*Multi-Directional Path Aggregation* — $L_r(p, d)$):** Görüntü üzerinde yatay, dikey ve çapraz olmak üzere **8 farklı yönden** 1 boyutlu dinamik programlama taraması yürütülür. Her $r$ yönünde bir pikselin yol maliyeti, komşu pikselin maliyetine eklenen yumuşak geçiş cezaları ($P_1$ ve $P_2$) ile güncellenir:
   $$L_r(p, d) = C(p, d) + \min \begin{cases} L_r(p - r, d) \\ L_r(p - r, d - 1) + P_1 \\ L_r(p - r, d + 1) + P_1 \\ \min_{k} L_r(p - r, k) + P_2 \end{cases} - \min_{k} L_r(p - r, k)$$
3. **Toplam Maliyet (*Cost Aggregation* — $S(y, x, d)$):** 8 farklı yönden gelen yol maliyetleri her piksel ve disparity adayı için toplanır ($S(p, d) = \sum_{r=1}^{8} L_r(p, d)$).
4. **Disparity Seçimi ve Tekillik Kontrolü (*Winner-Takes-All & Uniqueness Check*):** En düşük toplam maliyeti veren $d^*$ değeri seçilir ve ikincil en iyi eşleşmeyle arasında yeterli maliyet farkı bulunmayan belirsiz pikseller elenir.

---

## 2. Smoothness (Yumuşak Geçiş) Parametresi Ne İşe Yarar?

SGBM / SGBC algoritmasında **Smoothness (*yumuşak geçiş*) parametreleri ($P_1$ ve $P_2$)**, komşu piksellerin derinlik (*disparity*) değerlerinin birbirinden bağımsız ve rastgele sıçramasını engelleyerek haritada **mekânsal süreklilik (*spatial continuity*)** sağlayan ceza katsayılarıdır:

* **Dokusuz Yüzeylerde Gürültü Bastırma:** Düz duvarlar, gökyüzü veya tekrarlayan desenler gibi eşleştirme belirsizliğinin yüksek olduğu alanlarda tekil piksellerin hatalı derinliğe atlamasını engeller ve komşularıyla uyumlu pürüzsüz yüzeyler oluşturur.
* **Eğimli Yüzeyler ile Keskin Nesne Sınırlarını Ayırma (İki Kademeli Ceza):**
  * **$P_1$ (Küçük Değişim Cezası):** Komşu iki piksel arasındaki kayma farkı tam `1` piksel olduğunda ($\vert{}d_p - d_q\vert{} = 1$) uygulanır. Kameraya eğik duran (*slanted*) düzlemleri ve kavisli yüzeyleri bozmadan korumak için küçük tutulur.
  * **$P_2$ (Büyük Değişim Cezası — $P_2 > P_1$):** Komşu pikseller arasındaki fark `1` pikselden büyük olduğunda ($\vert{}d_p - d_q\vert{} > 1$) uygulanır. Tekil gürültü sıçramalarını cezalandırırken sabit bir üst sınır sunduğu için gerçek nesne kenarlarındaki (*object boundaries*) ani derinlik geçişlerine izin verir.
* **Parametre Seçiminin Etkisi:**

| Smoothness Ayarı | Etki ve Görsel Sonuç |
| :--- | :--- |
| **Çok Düşük ($P_1, P_2 \to 0$)** | Komşuluk cezası ortadan kalkar; algoritma klasik yerel blok eşleştirmeye yaklaşır ve haritada tuz-biber benzeri gürültü lekeleri (*speckle noise*) artar. |
| **Dengeli ($P_1 = 8 B^2, P_2 = 32 B^2$)** | Yüzey içi derinlik geçişleri pürüzsüzleşirken nesne kenarları keskin biçimde korunur. |
| **Çok Yüksek ($P_1, P_2 \gg 0$)** | Harita aşırı pürüzsüzleşir (*over-smoothing*); ince detaylar kaybolur ve ön plandaki nesnenin derinliği arka plana taşar (*edge bleeding*). |

---

## 3. Görsel Karşılaştırma

| Düşük Smoothness (`P1=20, P2=80`) | İdeal Smoothness (`P1=200, P2=800` - Gri) | İdeal Smoothness (`P1=200, P2=800` - Renkli) |
| :---: | :---: | :---: |
| ![Düşük Smoothness](output_images/1_sgbm_dusuk_smoothness.jpg) | ![İdeal Gri](output_images/2_sgbm_ideal_gray.jpg) | ![İdeal Renkli](output_images/3_sgbm_ideal_color.jpg) |

### Düşük vs. İdeal Smoothness Yan Yana Kıyaslama
![Smoothness Karşılaştırma](output_images/4_smoothness_etkisi_karsilastirma.jpg)

---

## 4. Terminal Çıktısı ve Parametre Özeti

```text
=====================================================================
MANUEL SGBM / SGBC (8 YONLU YOL BIRLESTIRME) SONUC RAPORU
=====================================================================
Goruntu Boyutu          : 641 x 555
Blok Boyutu / Disparity : 5x5 / 0-63 px
Smoothness Cezalari     : P1 = 200, P2 = 800
Calisma Suresi          : <terminaldeki_ms_degerini_yapistir> ms
Gecerli Piksel Orani    : %<terminaldeki_yuzde_degerini_yapistir>
=====================================================================