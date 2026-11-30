#include <iostream>
#include <cmath>
#include <algorithm>
#include <iomanip>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

// =========================================================================
// 1. KENDİ YAZDIĞIMIZ BGR -> GRAYSCALE DÖNÜŞÜM FONKSİYONU (Tek Kanallı)
// =========================================================================
Mat customBGR2Gray(const Mat& bgrImg) {
    if (bgrImg.empty() || bgrImg.channels() != 3) {
        cerr << "Gecersiz 3 kanalli renkli goruntu!" << endl;
        return Mat();
    }

    int rows = bgrImg.rows;
    int cols = bgrImg.cols;

    // Tek kanallı (CV_8UC1) boş gri tonlamalı görüntü matrisi oluştur
    Mat grayImg(rows, cols, CV_8UC1);

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            Vec3b pixel = bgrImg.at<Vec3b>(r, c);
            double b = static_cast<double>(pixel[0]); // Blue
            double g = static_cast<double>(pixel[1]); // Green
            double rVal = static_cast<double>(pixel[2]); // Red

            // ITU-R BT.601 Luminance ağırlıkları ile tek kanal parlaklık hesabı
            double luminance = 0.299 * rVal + 0.587 * g + 0.114 * b;

            // [0, 255] aralığına sıkıştırıp en yakın tam sayıya yuvarla
            int clamped = static_cast<int>(round(max(0.0, min(255.0, luminance))));
            grayImg.at<uchar>(r, c) = static_cast<uchar>(clamped);
        }
    }

    return grayImg;
}

// =========================================================================
// 2. EŞLEŞEN PİKSELLERİN MUTLAK FARKLARININ TOPLAMINI (SAD) HESAPLAMA
// =========================================================================
long long computeTotalAbsoluteError(const Mat& img1, const Mat& img2, int& diffPixelCount, int& maxPixelDiff) {
    long long totalError = 0;
    diffPixelCount = 0;
    maxPixelDiff = 0;

    for (int r = 0; r < img1.rows; ++r) {
        for (int c = 0; c < img1.cols; ++c) {
            // İşaretsiz (uchar) taşmasını önlemek için int türüne çevirerek fark al
            int val1 = static_cast<int>(img1.at<uchar>(r, c));
            int val2 = static_cast<int>(img2.at<uchar>(r, c));
            int diff = abs(val1 - val2);

            totalError += diff;
            if (diff > 0) {
                diffPixelCount++;
            }
            if (diff > maxPixelDiff) {
                maxPixelDiff = diff;
            }
        }
    }

    return totalError;
}

int main() {
    // 1. Renkli görüntüyü oku
    Mat colorImg = imread("input_images/images5.jpg", IMREAD_COLOR);
    if (colorImg.empty()) {
        cout << "Renkli goruntu okunamadi!" << endl;
        return -1;
    }

    // 2. OpenCV'nin hazır fonksiyonu ile tek kanallı gri tonlamalı dönüşüm
    Mat opencvGray;
    cvtColor(colorImg, opencvGray, COLOR_BGR2GRAY);

    // 3. Kendi yazdığımız fonksiyon ile tek kanallı gri tonlamalı dönüşüm
    Mat customGray = customBGR2Gray(colorImg);

    // 4. Eşleşen piksellerin mutlak farklarının toplamını (hata değerini) hesapla
    int diffPixelCount = 0;
    int maxPixelDiff = 0;
    long long totalAbsError = computeTotalAbsoluteError(opencvGray, customGray, diffPixelCount, maxPixelDiff);

    long long totalPixels = static_cast<long long>(colorImg.rows) * colorImg.cols;
    double meanAbsError = static_cast<double>(totalAbsError) / totalPixels;

    // 5. Sonuçları ve kanal doğrulamasını terminale raporla
    cout << "=====================================================================" << endl;
    cout << "GRİ TONLAMALI DÖNÜŞÜM VE PİKSEL HATA RAPORU" << endl;
    cout << "=====================================================================" << endl;
    cout << "Goruntu Boyutu               : " << colorImg.cols << " x " << colorImg.rows
         << " (" << totalPixels << " piksel)" << endl;
    cout << "OpenCV Cikti Kanal Sayisi    : " << opencvGray.channels() << " (CV_8UC1)" << endl;
    cout << "Manuel Cikti Kanal Sayisi    : " << customGray.channels() << " (CV_8UC1)" << endl;
    cout << "---------------------------------------------------------------------" << endl;
    cout << "Mutlak Farklarin Toplami (SAD): " << totalAbsError << endl;
    cout << "Piksel Basina Ortalama Hata   : " << fixed << setprecision(6) << meanAbsError << endl;
    cout << "Farkli Deger Alan Piksel Sayisi: " << diffPixelCount << " / " << totalPixels << endl;
    cout << "Maksimum Tekil Piksel Farki   : " << maxPixelDiff << " (0-255 olceginde)" << endl;
    cout << "=====================================================================" << endl;

    // 6. Her iki çıktı görüntüsünü kaydet
    imwrite("output_images/hafta5_gorev3_opencv_gray.jpg", opencvGray);
    imwrite("output_images/hafta5_gorev3_custom_gray.jpg", customGray);

    cout << "Gorseller output_images klasorune kaydedildi:" << endl;
    cout << "- output_images/hafta5_gorev3_opencv_gray.jpg" << endl;
    cout << "- output_images/hafta5_gorev3_custom_gray.jpg" << endl;

    return 0;
}