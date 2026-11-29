#include <iostream>
#include <opencv2/opencv.hpp>
#include <cmath>

using namespace std;
using namespace cv;

int main() {
    // 1. Resmi gri tonlamalı (tek kanallı) oku
    string imgPath = "input_images/g_i_image2.jpg";
    Mat img = imread(imgPath, IMREAD_GRAYSCALE);

    if (img.empty()) {
        cout << "Goruntu bulunamadi!" << endl;
        return -1;
    }

    int toplamPiksel = img.rows * img.cols;

    // 2. HİSTOGRAM ÇIKARMA
    // 0'dan 255'e kadar her gri tonunun kaç kez geçtiğini sayıyoruz
    int hist[256] = {0};
    for (int r = 0; r < img.rows; r++) {
        for (int c = 0; c < img.cols; c++) {
            int pikselDegeri = img.at<uchar>(r, c);
            hist[pikselDegeri]++;
        }
    }

    // 3. KÜMÜLATİF DAĞILIM FONKSİYONU (CDF) HESAPLAMA
    // Her bir histogram değerini kendinden öncekilerle toplayarak birikimli dağılımı buluyoruz
    int cdf[256] = {0};
    cdf[0] = hist[0];
    for (int i = 1; i < 256; i++) {
        cdf[i] = cdf[i - 1] + hist[i];
    }

    // 4. CDF DEĞERLERİNİ [0, 255] ARALIĞINA ÖLÇEKLEME (EŞİTLEME HARİTASI)
    // Formül: round((CDF[i] / ToplamPikselSayisi) * 255)
    uchar esitlemeHaritasi[256] = {0};
    for (int i = 0; i < 256; i++) {
        double oran = (double)cdf[i] / toplamPiksel;
        esitlemeHaritasi[i] = saturate_cast<uchar>(round(oran * 255.0));
    }

    // 5. HİSTOGRAM EŞİTLEME İŞLEMİ (YENİ PİKSELLERİ ATAMA)
    // Orijinal resimdeki pikselleri okuyup, hazırladığımız haritadaki yeni değerleriyle değiştiriyoruz
    Mat esitlenmis = Mat::zeros(img.size(), img.type());
    for (int r = 0; r < img.rows; r++) {
        for (int c = 0; c < img.cols; c++) {
            int orijinalPiksel = img.at<uchar>(r, c);
            esitlenmis.at<uchar>(r, c) = esitlemeHaritasi[orijinalPiksel];
        }
    }

    // 6. KARŞILAŞTIRMA VE KAYDETME
    Mat karsilastirma;
    hconcat(img, esitlenmis, karsilastirma); // Orijinal ve eşitlenmiş resmi yan yana koy
    imwrite("output_images/hafta3_histogram_esitleme.jpg", karsilastirma);

    cout << "Manuel Histogram, CDF ve Esitleme islemleri tamamlandi. Gorsel kaydedildi." << endl;

    return 0;
}