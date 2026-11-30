#include <iostream>
#include <vector>
#include <cmath>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

// --- MANUEL CLAHE ALGORİTMASI ---
void manualCLAHE(const Mat& src, Mat& dst, int gridX, int gridY, double clipMultiplier) {
    dst = Mat::zeros(src.size(), src.type());
    int w = src.cols;
    int h = src.rows;
    int tileW = w / gridX;
    int tileH = h / gridY;
    int totalPixels = tileW * tileH;
    
    // Dinamik Kırpma Eşiği (OpenCV mantığıyla orantılı)
    int clipLimit = max(1, (int)(clipMultiplier * totalPixels / 256));

    // Her ızgara için dönüşüm haritalarını (CDF) tutacağımız 3 boyutlu vektör
    vector<vector<vector<int>>> mappings(gridY, vector<vector<int>>(gridX, vector<int>(256, 0)));

    // 1. ADIM: Her ızgara (tile) için histogram, kırpma ve CDF hesaplama
    for (int i = 0; i < gridY; i++) {
        for (int j = 0; j < gridX; j++) {
            int hist[256] = {0};

            // Izgaranın histogramını çıkar
            int startY = i * tileH;
            int startX = j * tileW;
            for (int y = startY; y < startY + tileH; y++) {
                for (int x = startX; x < startX + tileW; x++) {
                    hist[src.at<uchar>(y, x)]++;
                }
            }

            // Contrast Limiting (Gürültü Kırpma İşlemi)
            int excess = 0;
            for (int k = 0; k < 256; k++) {
                if (hist[k] > clipLimit) {
                    excess += (hist[k] - clipLimit);
                    hist[k] = clipLimit;
                }
            }

            // Kırpılan fazlalıkları tüm renklere eşit dağıt
            int redist = excess / 256;
            int remainder = excess % 256;
            for (int k = 0; k < 256; k++) {
                hist[k] += redist;
                if (remainder > 0) {
                    hist[k]++;
                    remainder--;
                }
            }

            // CDF (Kümülatif Dağılım) Hesapla ve 0-255 arasına ölçekle
            int cdf = 0;
            for (int k = 0; k < 256; k++) {
                cdf += hist[k];
                mappings[i][j][k] = saturate_cast<uchar>(round((double)cdf / totalPixels * 255.0));
            }
        }
    }

    // 2. ADIM: Bilineer İnterpolasyon ile Geçişleri Yumuşatma
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            int pixelVal = src.at<uchar>(y, x);

            // Pikselin merkezine en yakın 4 ızgaranın koordinatlarını bul
            double tx = ((double)x / tileW) - 0.5;
            double ty = ((double)y / tileH) - 0.5;

            int x1 = floor(tx);
            int y1 = floor(ty);
            int x2 = x1 + 1;
            int y2 = y1 + 1;

            double x_weight = tx - x1;
            double y_weight = ty - y1;

            // Dizi dışına çıkmamak için sınırları (0 ile grid-1 arasına) kısıtla
            int xi1 = max(0, min(x1, gridX - 1));
            int xi2 = max(0, min(x2, gridX - 1));
            int yi1 = max(0, min(y1, gridY - 1));
            int yi2 = max(0, min(y2, gridY - 1));

            // Komşu 4 ızgaranın bu piksel için önerdiği yeni değerler
            int p11 = mappings[yi1][xi1][pixelVal]; // Sol Üst
            int p12 = mappings[yi1][xi2][pixelVal]; // Sağ Üst
            int p21 = mappings[yi2][xi1][pixelVal]; // Sol Alt
            int p22 = mappings[yi2][xi2][pixelVal]; // Sağ Alt

            // Çapraz (Bilineer) Ağırlıklandırma
            double interp = (p11 * (1.0 - x_weight) * (1.0 - y_weight)) +
                            (p12 * x_weight * (1.0 - y_weight)) +
                            (p21 * (1.0 - x_weight) * y_weight) +
                            (p22 * x_weight * y_weight);

            dst.at<uchar>(y, x) = saturate_cast<uchar>(interp);
        }
    }
}

int main() {
    string imgPath = "input_images/g_i_image2.jpg";
    Mat img = imread(imgPath, IMREAD_GRAYSCALE);

    if (img.empty()) {
        cout << "Goruntu okunamadi!" << endl;
        return -1;
    }

    // --- 1. HAZIR FONKSİYON İLE CLAHE (OpenCV) ---
    Mat cvClaheRes;
    Ptr<CLAHE> clahe = createCLAHE();
    clahe->setClipLimit(4.0);
    clahe->setTilesGridSize(Size(8, 8));
    clahe->apply(img, cvClaheRes);

    // --- 2. MANUEL GERÇEKLEME İLE CLAHE ---
    Mat manuelClaheRes;
    // Izgara boyutu: 8x8, Kırpma Çarpanı: 4.0
    manualCLAHE(img, manuelClaheRes, 8, 8, 4.0);

    // Karşılaştırma için yan yana ekleme (Orijinal | Hazır CLAHE | Manuel CLAHE)
    Mat tablo(img.rows, img.cols * 3, CV_8UC1);
    img.copyTo(tablo(Rect(0, 0, img.cols, img.rows)));
    cvClaheRes.copyTo(tablo(Rect(img.cols, 0, img.cols, img.rows)));
    manuelClaheRes.copyTo(tablo(Rect(img.cols * 2, 0, img.cols, img.rows)));

    // Renkli etiketler eklemek için BGR'a çevir
    Mat gorselRenkli;
    cvtColor(tablo, gorselRenkli, COLOR_GRAY2BGR);
    putText(gorselRenkli, "1. Orijinal", Point(10, 30), FONT_HERSHEY_SIMPLEX, 0.8, Scalar(0, 0, 255), 2);
    putText(gorselRenkli, "2. OpenCV CLAHE", Point(img.cols + 10, 30), FONT_HERSHEY_SIMPLEX, 0.8, Scalar(0, 0, 255), 2);
    putText(gorselRenkli, "3. Manuel CLAHE", Point(img.cols * 2 + 10, 30), FONT_HERSHEY_SIMPLEX, 0.8, Scalar(0, 0, 255), 2);

    imwrite("output_images/hafta3_clahe_karsilastirma.jpg", gorselRenkli);
    cout << "CLAHE islemleri tamamlandi. 'hafta3_clahe_karsilastirma.jpg' dosyasi kaydedildi." << endl;

    return 0;
}
/*
=======================================================================
GÖREV 3 RAPORU: CLAHE VE GERÇEKLEMESİ
=======================================================================
Global histogram eşitleme işlemi (önceki görev), görüntünün her yerini 
aynı oranda aydınlatmaya çalıştığı için bölgesel gürültüleri patlatabilir. 
CLAHE (Contrast Limited Adaptive Histogram Equalization) bu sorunu üç ana 
adımla çözer:

1. Bölgesellik (Adaptive): Görüntüyü 8x8 gibi küçük ızgaralara böler. Sisli 
   bir yolda, gökyüzünün histogramı ile asfaltın histogramı ayrı ayrı hesaplanır.
2. Kontrast Sınırlandırma (Clip Limit): Her ızgaranın histogramında çok yüksek 
   sayıda tekrar eden değerler (gürültü tepe noktaları) varsa, belirlenen 
   eşik değerinden (Clip Limit) fazlasını tıraşlar ve tüm piksellere eşit dağıtır.
3. Bilineer İnterpolasyon: Izgaralar arası geçişlerde kare kare (bloklanma) 
   izlerinin kalmaması için, her pikselin nihai değeri kendisine en yakın 
   4 ızgara merkezinin oranlarına (uzaklığına) göre ağırlıklı olarak hesaplanır.

Sonuç Görseli: Hem OpenCV'nin hazır fonksiyonu hem de kodladığımız manuel 
gerçekleme, resimdeki ince sis tabakasını dengeli bir şekilde kaldırmış ve 
gökyüzünde herhangi bir piksel patlaması yaratmadan ağaç dokularını belirginleştirmiştir.
=======================================================================
*/