#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>
#include <iomanip>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

// =========================================================================
// FONKSİYON POINTER (FUNCTION POINTER) TANIMI
// =========================================================================
typedef Mat (*ColorSpaceFunc)(const Mat&);

struct ConversionTask {
    string name;                    // Dönüşüm adı
    ColorSpaceFunc customConvert;   // Manuel dönüşüm fonksiyonunun pointer'ı
    ColorConversionCodes cvCode;    // Karşılık gelen OpenCV cvtColor kodu
    string outputPath;              // Kaydedilecek çıktı dosya yolu
    bool useHsvInput;               // HSV -> BGR testi için HSV giriş kullanma bayrağı
};

// =========================================================================
// 1. BGR -> RGB DÖNÜŞÜM FONKSİYONU
// =========================================================================
Mat customBGR2RGB(const Mat& src) {
    Mat dst(src.rows, src.cols, CV_8UC3);
    for (int r = 0; r < src.rows; ++r) {
        for (int c = 0; c < src.cols; ++c) {
            Vec3b bgr = src.at<Vec3b>(r, c);
            // B (0) ve R (2) kanallarını yer değiştir
            dst.at<Vec3b>(r, c) = Vec3b(bgr[2], bgr[1], bgr[0]);
        }
    }
    return dst;
}

// =========================================================================
// 2. RGB -> BGR DÖNÜŞÜM FONKSİYONU
// =========================================================================
Mat customRGB2BGR(const Mat& src) {
    Mat dst(src.rows, src.cols, CV_8UC3);
    for (int r = 0; r < src.rows; ++r) {
        for (int c = 0; c < src.cols; ++c) {
            Vec3b rgb = src.at<Vec3b>(r, c);
            // R (0) ve B (2) kanallarını yer değiştir
            dst.at<Vec3b>(r, c) = Vec3b(rgb[2], rgb[1], rgb[0]);
        }
    }
    return dst;
}

// =========================================================================
// 3. BGR -> HSV DÖNÜŞÜM FONKSİYONU (OpenCV 8-bit Ölçeği: H[0-179], S[0-255], V[0-255])
// =========================================================================
Mat customBGR2HSV(const Mat& src) {
    Mat dst(src.rows, src.cols, CV_8UC3);

    for (int r = 0; r < src.rows; ++r) {
        for (int c = 0; c < src.cols; ++c) {
            Vec3b bgr = src.at<Vec3b>(r, c);
            int b = bgr[0];
            int g = bgr[1];
            int red = bgr[2];

            int vMax = max({b, g, red});
            int vMin = min({b, g, red});
            int diff = vMax - vMin;

            // Value (Parlaklık)
            int v = vMax;

            // Saturation (Doygunluk)
            int s = 0;
            if (vMax != 0) {
                s = static_cast<int>(round((255.0 * diff) / vMax));
            }

            // Hue (Renk Özü - Derece cinsinden [0, 360), ardından 8-bit için 2'ye bölünür)
            double hDeg = 0.0;
            if (diff != 0) {
                if (vMax == red) {
                    hDeg = 60.0 * (static_cast<double>(g - b) / diff);
                } else if (vMax == g) {
                    hDeg = 120.0 + 60.0 * (static_cast<double>(b - red) / diff);
                } else {
                    hDeg = 240.0 + 60.0 * (static_cast<double>(red - g) / diff);
                }
                if (hDeg < 0.0) {
                    hDeg += 360.0;
                }
            }

            int h = static_cast<int>(round(hDeg / 2.0));
            if (h >= 180) h = 0;

            dst.at<Vec3b>(r, c) = Vec3b(
                static_cast<uchar>(max(0, min(179, h))),
                static_cast<uchar>(max(0, min(255, s))),
                static_cast<uchar>(max(0, min(255, v)))
            );
        }
    }
    return dst;
}

// =========================================================================
// 4. HSV -> BGR DÖNÜŞÜM FONKSİYONU
// =========================================================================
Mat customHSV2BGR(const Mat& src) {
    Mat dst(src.rows, src.cols, CV_8UC3);

    for (int r = 0; r < src.rows; ++r) {
        for (int c = 0; c < src.cols; ++c) {
            Vec3b hsv = src.at<Vec3b>(r, c);
            double h = hsv[0] * 2.0;          // [0, 180) -> [0, 360)
            double s = hsv[1] / 255.0;        // [0, 1]
            double v = hsv[2] / 255.0;        // [0, 1]

            double chroma = v * s;
            double x = chroma * (1.0 - abs(fmod(h / 60.0, 2.0) - 1.0));
            double m = v - chroma;

            double rPrime = 0.0, gPrime = 0.0, bPrime = 0.0;
            if (h >= 0.0 && h < 60.0) {
                rPrime = chroma; gPrime = x; bPrime = 0.0;
            } else if (h >= 60.0 && h < 120.0) {
                rPrime = x; gPrime = chroma; bPrime = 0.0;
            } else if (h >= 120.0 && h < 180.0) {
                rPrime = 0.0; gPrime = chroma; bPrime = x;
            } else if (h >= 180.0 && h < 240.0) {
                rPrime = 0.0; gPrime = x; bPrime = chroma;
            } else if (h >= 240.0 && h < 300.0) {
                rPrime = x; gPrime = 0.0; bPrime = chroma;
            } else {
                rPrime = chroma; gPrime = 0.0; bPrime = x;
            }

            int bOut = static_cast<int>(round((bPrime + m) * 255.0));
            int gOut = static_cast<int>(round((gPrime + m) * 255.0));
            int rOut = static_cast<int>(round((rPrime + m) * 255.0));

            dst.at<Vec3b>(r, c) = Vec3b(
                static_cast<uchar>(max(0, min(255, bOut))),
                static_cast<uchar>(max(0, min(255, gOut))),
                static_cast<uchar>(max(0, min(255, rOut)))
            );
        }
    }
    return dst;
}

// =========================================================================
// SAYISAL HATA KIYASLAMA FONKSİYONU (SAD - Mutlak Farkların Toplamı)
// =========================================================================
long long calculateSADError(const Mat& cvImg, const Mat& customImg, long long& diffElements) {
    long long sad = 0;
    diffElements = 0;

    for (int r = 0; r < cvImg.rows; ++r) {
        for (int c = 0; c < cvImg.cols; ++c) {
            Vec3b p1 = cvImg.at<Vec3b>(r, c);
            Vec3b p2 = customImg.at<Vec3b>(r, c);

            for (int ch = 0; ch < 3; ++ch) {
                int diff = abs(static_cast<int>(p1[ch]) - static_cast<int>(p2[ch]));
                sad += diff;
                if (diff > 0) {
                    diffElements++;
                }
            }
        }
    }
    return sad;
}

int main() {
    // 1. Girdi görüntüsünü BGR formatında oku
    Mat bgrImg = imread("input_images/images5.jpg", IMREAD_COLOR);
    if (bgrImg.empty()) {
        cout << "Goruntu okunamadi!" << endl;
        return -1;
    }

    // HSV -> BGR dönüşüm testi için referans HSV görüntüsü
    Mat hsvImg;
    cvtColor(bgrImg, hsvImg, COLOR_BGR2HSV);

    // 2. Fonksiyon Pointer'ları içeren dönüşüm görev tablosu
    vector<ConversionTask> tasks = {
        {"BGR -> RGB", &customBGR2RGB, COLOR_BGR2RGB, "output_images/hafta5_gorev4_bgr2rgb.jpg", false},
        {"RGB -> BGR", &customRGB2BGR, COLOR_RGB2BGR, "output_images/hafta5_gorev4_rgb2bgr.jpg", false},
        {"BGR -> HSV", &customBGR2HSV, COLOR_BGR2HSV, "output_images/hafta5_gorev4_bgr2hsv.jpg", false},
        {"HSV -> BGR", &customHSV2BGR, COLOR_HSV2BGR, "output_images/hafta5_gorev4_hsv2bgr.jpg", true}
    };

    long long totalElements = static_cast<long long>(bgrImg.rows) * bgrImg.cols * 3;

    cout << "==================================================================================" << endl;
    cout << "FONKSİYON POINTER TABANLI RENK UZAYI DÖNÜŞÜMÜ VE OPENCV HATA RAPORU" << endl;
    cout << "Goruntu Boyutu: " << bgrImg.cols << " x " << bgrImg.rows
         << " (Toplam " << totalElements << " kanal elemani)" << endl;
    cout << "==================================================================================" << endl;
    cout << left << setw(15) << "Donusum"
         << " | " << setw(22) << "Toplam Hata (SAD)"
         << " | " << setw(20) << "Ortalama Hata (MAE)"
         << " | " << "Farkli Eleman" << endl;
    cout << "----------------------------------------------------------------------------------" << endl;

    // 3. Her dönüşümü fonksiyon pointer'ı üzerinden çağır ve OpenCV ile kıyasla
    for (const auto& task : tasks) {
        const Mat& inputSource = task.useHsvInput ? hsvImg : bgrImg;

        // Fonksiyon pointer üzerinden kendi dönüşümümüzü çalıştır
        ColorSpaceFunc funcPtr = task.customConvert;
        Mat customResult = funcPtr(inputSource);

        // OpenCV'nin hazır renk uzayı dönüşümünü çalıştır
        Mat opencvResult;
        cvtColor(inputSource, opencvResult, task.cvCode);

        // Mutlak farkların toplamını (SAD) hesapla
        long long diffElements = 0;
        long long sadError = calculateSADError(opencvResult, customResult, diffElements);
        double maeError = static_cast<double>(sadError) / totalElements;

        cout << left << setw(15) << task.name
             << " | " << setw(22) << sadError
             << " | " << fixed << setprecision(6) << setw(20) << maeError
             << " | " << diffElements << " / " << totalElements << endl;

        imwrite(task.outputPath, customResult);
    }

    cout << "==================================================================================" << endl;
    cout << "Tum donusturulmus goruntuler output_images klasorune kaydedildi." << endl;

    return 0;
}