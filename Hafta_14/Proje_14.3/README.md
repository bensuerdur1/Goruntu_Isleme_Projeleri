# Hafta 14 — Caltech-101 Çok Sınıflı Görüntü Sınıflandırma (k-NN)

Bu klasör, **Caltech-101** veri kümesinden seçilen 5 sınıf (`airplanes`, `Motorbikes`, `watch`, `bonsai`, `butterfly`) üzerinde katmanlı veri ayrımı, çoklu öznitelik çıkarımı ve özel k-NN sınıflandırıcısının `cv::ml::KNearest` ile karşılaştırılması adımlarını içerir.

- **Veri Kümesi:** [Caltech-101 (CaltechDATA)](https://data.caltech.edu/records/mzrjq-6wc02)
- **Geliştirme Ortamı:** macOS (Apple Silicon), C++17 (`clang++`), OpenCV `5.0.0_12`
- **Tekrarlanabilirlik:** Sabit rastgelelik tohumu (`SEED = 42`), deterministik dosya sıralaması ve manifest kayıtları

---

## Klasör Yapısı

```text
Hafta_14/
├── README.md
├── Proje_14.1/                  # Stratified Train/Test Split (%70 / %30, SEED=42)
│   ├── main.cpp
│   ├── manifests/
│   │   ├── train_manifest.csv
│   │   ├── test_manifest.csv
│   │   └── split_raporu.txt
│   └── output_images/
│       └── 1_train_test_ornekleri.jpg
├── Proje_14.2/                  # 128x128 ROI -> Color Hist + LBP + HoG (2116 boyut)
│   ├── main.cpp
│   ├── features/
│   │   ├── label_map.csv
│   │   └── feature_raporu.txt   # X_*.bin ve y_*.bin dosyaları .gitignore kapsamındadır
│   └── output_images/
│       └── 1_oznitelik_cikarimi_ornek.jpg
└── Proje_14.3/                  # Custom k-NN vs cv::ml::KNearest (k = 1, 3, 5)
    ├── main.cpp
    ├── results/
    │   ├── karsilastirma_raporu.txt
    │   └── tahminler_k1_k3_k5.csv
    └── output_images/
        ├── 1_knn_karsilastirma_grafigi.jpg
        └── 2_confusion_matrix_k_en_iyi.jpg
```

---

## Görev 14.1 — Katmanlı (Stratified) Eğitim / Test Ayrımı

Her sınıftan en fazla `100` geçerli görüntü alfabetik sıralama ve sabit tohum (`SEED = 42`) ile karıştırılarak alınmış; sınıf oranları korunacak biçimde `%70` eğitim ve `%30` test kümelerine ayrılmıştır. Eğitim ve test kümeleri arasında ortak dosya bulunmadığı (veri sızıntısı = `0`) doğrulanmıştır.

| Label ID | Sınıf | Seçilen (≤100) | Eğitim (~%70) | Test (~%30) |
| :---: | :--- | :---: | :---: | :---: |
| 0 | `airplanes` | 100 | 70 | 30 |
| 1 | `Motorbikes` | 100 | 70 | 30 |
| 2 | `watch` | 100 | 70 | 30 |
| 3 | `bonsai` | 100 | 70 | 30 |
| 4 | `butterfly` | 91 | 64 | 27 |
| — | **Toplam** | **491** | **344 (%70.06)** | **147 (%29.94)** |

*(Sınıf bazlı sayılar `Proje_14.3` matris boyutları `344×2116` / `147×2116` ve karışıklık matrisi satır toplamlarıyla doğrulanmıştır.)*

---

## Görev 14.2 — Öznitelik Çıkarımı ve Matris Oluşturma

Her görüntü `128×128` piksele yeniden boyutlandırıldıktan sonra (`INTER_AREA` / `INTER_LINEAR`) üç farklı öznitelik çıkarılmış, her biri ayrı ayrı **L2-normalize** edilip uç uca eklenmiş ve birleşik vektör tekrar birim uzunluğa ölçeklenmiştir:

| Öznitelik | İndeks Aralığı | Boyut | Parametreler |
| :--- | :---: | :---: | :--- |
| **Renk Histogramı** | `[0..95]` | 96 | BGR kanalları, kanal başına `32` bin, L2-normalize |
| **LBP (Doku)** | `[96..351]` | 256 | Gri görüntü, 8-komşuluk (`P=8, R=1`), L2-normalize |
| **HoG (Şekil/Gradyan)** | `[352..2115]` | 1764 | `16×16` hücre, `2×2` hücre blok, `9` yönsüz açı bölmesi (`0°–180°`), L2-Hys + L2-normalize |
| **Birleşik Vektör** | `[0..2115]` | **2116** | `L2` birim normalizasyonlu |

Oluşturulan OpenCV veri yapıları:
- `X_train`: `344 × 2116` (`CV_32F`) — `y_train`: `344 × 1` (`CV_32S`)
- `X_test`: `147 × 2116` (`CV_32F`) — `y_test`: `147 × 1` (`CV_32S`)

---

## Görev 14.3 — Özel k-NN ve `cv::ml::KNearest` Karşılaştırması

13. haftada gerçeklenen **Öklid Uzaklığı** (`euclideanDistance`) ve **Kosinüs Benzerliği** (`cosineSimilarity`) ölçütleri kullanılarak yazılan özel k-NN sınıflandırıcısı, `cv::ml::KNearest::BRUTE_FORCE` ile `k = 1, 3, 5` değerlerinde karşılaştırılmıştır.

### Genel Doğruluk, Uyum ve Mesafe Farkı

| `k` | Custom k-NN (Öklid) | Custom k-NN (Kosinüs) | `cv::ml::KNearest` | Uyum (Öklid vs OpenCV) | Uyum (Öklid vs Kosinüs) | Maks. Uzaklık Farkı |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **%83.67 (123/147)** | **%83.67 (123/147)** | **%83.67 (123/147)** | %100.00 (147/147) | %100.00 (147/147) | `3.18e-07` |
| **3** | %78.91 (116/147) | %78.91 (116/147) | %76.87 (113/147) | %94.56 (139/147) | %100.00 (147/147) | `4.35e-07` |
| **5** | %79.59 (117/147) | %79.59 (117/147) | %75.51 (111/147) | %94.56 (139/147) | %100.00 (147/147) | `4.35e-07` |

### Test Kümesi Tahmin Süreleri

| `k` | Custom k-NN (Öklid) | Custom k-NN (Kosinüs) | `cv::ml::KNearest` | Yaklaşık Hızlanma |
| :---: | :---: | :---: | :---: | :---: |
| **1** | 92.98 ms | 91.60 ms | 7.96 ms | ~11.7× |
| **3** | 126.12 ms | 111.85 ms | 6.83 ms | ~18.5× |
| **5** | 104.59 ms | 104.14 ms | 6.18 ms | ~16.9× |

### Sınıf Bazlı Doğruluk Özeti (Custom k-NN — Öklid)

| Sınıf | Test Sayısı | `k = 1` | `k = 3` | `k = 5` |
| :--- | :---: | :---: | :---: | :---: |
| `airplanes` | 30 | %93.3 (28) | %90.0 (27) | %96.7 (29) |
| `Motorbikes` | 30 | %100.0 (30) | %93.3 (28) | %96.7 (29) |
| `watch` | 30 | %70.0 (21) | %73.3 (22) | %66.7 (20) |
| `bonsai` | 30 | %86.7 (26) | %90.0 (27) | %90.0 (27) |
| `butterfly` | 27 | %66.7 (18) | %44.4 (12) | %44.4 (12) |

### Temel Bulgular

1. **Matematiksel Tutarlılık:** Özel Öklid uzaklıkları ile OpenCV'nin mesafeleri arasındaki maksimum fark `4.35e-07` seviyesinde (`CV_32F` kayan nokta yuvarlama farkı) kalmıştır. Birleştirilmiş vektörler L2-normalize edildiği için $\|u - v\|_2^2 = 2 - 2\cos(u, v)$ bağıntısı uyarınca Öklid ve Kosinüs ölçütleri tüm `k` değerlerinde birebir aynı tahminleri (`147/147`) üretmiştir.
2. **Eşit Oy Kırma (*Tie-Breaking*) Farkı:** `k = 3` ve `k = 5` için oluşan toplam 16 farklı tahminin tamamında OpenCV, etiket sırası daha küçük olan sınıfı (`airplanes < Motorbikes < watch < bonsai < butterfly`) seçmiştir. Özel k-NN kodunda eşitlikler en yakın komşu uzaklığına göre bozulduğu için `k = 3`te (`+3` doğru; 8 farkta 4'e 1) ve `k = 5`te (`+6` doğru; 8 farkta 6'ya 0) daha yüksek doğruluk elde edilmiştir.
3. **`k` Değerinin Etkisi:** En yüksek genel başarı `k = 1` (%83.67) ile alınmıştır. `2116` boyutlu uzayda sınıf başına sınırlı eğitim örneği bulunduğu için `k` büyüdükçe arka plan dokusu değişken olan `butterfly` sınıfı (`%66.7 → %44.4`) daha uzak `bonsai` ve `watch` örnekleriyle karışmıştır.
4. **Çalışma Süresi:** `cv::ml::KNearest`, optimize bellek yerleşimi ve vektörleştirilmiş hesaplama sayesinde skaler C++ döngülerine kıyasla ~12–18× daha hızlı çalışmıştır.

---

## Yeniden Çalıştırma Komutları (macOS / OpenCV 5)

Büyük ham veri (`raw_dataset/`, `split_data/`) ve ikili matris (`*.bin`) dosyaları `.gitignore` ile repo dışında tutulduğundan projeleri sırasıyla yeniden üretmek için:

```zsh
INC_DIR="/opt/homebrew/Cellar/opencv/5.0.0_12/include/opencv5"
LIB_DIR="/opt/homebrew/lib"

# 1. Caltech-101 5 sınıf raw_dataset/ altına kopyalandıktan sonra:
cd Hafta_14/Proje_14.1
clang++ -std=c++17 main.cpp -o main -I"$INC_DIR" -L"$LIB_DIR" \
    -lopencv_core -lopencv_imgproc -lopencv_imgcodecs -lopencv_highgui && ./main && rm -f main

# 2. Öznitelik çıkarımı (X_train/X_test CV_32F, y_train/y_test CV_32S):
cd ../Proje_14.2
clang++ -std=c++17 main.cpp -o main -I"$INC_DIR" -L"$LIB_DIR" \
    -lopencv_core -lopencv_imgproc -lopencv_imgcodecs && ./main && rm -f main

# 3. Özel k-NN ve cv::ml::KNearest karşılaştırması:
cd ../Proje_14.3
clang++ -std=c++17 -O2 main.cpp -o main -I"$INC_DIR" -L"$LIB_DIR" \
    -lopencv_core -lopencv_imgproc -lopencv_imgcodecs -lopencv_ml && ./main && rm -f main
```
