#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <cfloat>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

// =========================================================================
// ORTAK FONKSİYON POINTER (FUNCTION POINTER) TANIMI
// Tüm benzerlik fonksiyonları aynı 6 parametreyi alır ve double maliyet döndürür.
// Düşük maliyet (0'a yakın) = Yüksek blok benzerliği
// =========================================================================
typedef double (*SimilarityMetricFunc)(const Mat& leftGray, const Mat& rightGray,
                                       int x, int y, int d, int halfBlock);

struct MetricExperiment {
    string codeName;                 // Kısa ad (SAD, SSD, ZNCC)
    string fullName;                 // Açıklayıcı yöntem adı
    SimilarityMetricFunc metricPtr;  // İlgili fonksiyonun bellek adresi (Function Pointer)
    string grayOutputPath;           // Gri disparity çıktı yolu
    string colorOutputPath;          // Renkli disparity çıktı yolu
};

// =========================================================================
// 1. YÖNTEM: SAD (Sum of Absolute Differences - Mutlak Farkların Toplamı)
// =========================================================================
double computeSAD(const Mat& leftGray, const Mat& rightGray,
                  int x, int y, int d, int halfBlock) {
    double sad = 0.0;

    for (int wy = -halfBlock; wy <= halfBlock; ++wy) {
        const uchar* leftPtr  = leftGray.ptr<uchar>(y + wy);
        const uchar* rightPtr = rightGray.ptr<uchar>(y + wy);

        for (int wx = -halfBlock; wx <= halfBlock; ++wx) {
            int diff = static_cast<int>(leftPtr[x + wx]) - static_cast<int>(rightPtr[x + wx - d]);
            sad += (diff >= 0) ? diff : -diff;
        }
    }
    return sad;
}

// =========================================================================
// 2. YÖNTEM: SSD (Sum of Squared Differences - Kare Farkların Toplamı)
// =========================================================================
double computeSSD(const Mat& leftGray, const Mat& rightGray,
                  int x, int y, int d, int halfBlock) {
    double ssd = 0.0;

    for (int wy = -halfBlock; wy <= halfBlock; ++wy) {
        const uchar* leftPtr  = leftGray.ptr<uchar>(y + wy);
        const uchar* rightPtr = rightGray.ptr<uchar>(y + wy);

        for (int wx = -halfBlock; wx <= halfBlock; ++wx) {
            double diff = static_cast<double>(leftPtr[x + wx]) - static_cast<double>(rightPtr[x + wx - d]);
            ssd += diff * diff;
        }
    }
    return ssd;
}

// =========================================================================
// 3. YÖNTEM: ZNCC (Zero-Normalized Cross-Correlation Maliyeti: 1.0 - ZNCC)
// Tek geçişli (single-pass) varyans-kovaryans formülü ile optimize edilmiştir.
// =========================================================================
double computeZNCCCost(const Mat& leftGray, const Mat& rightGray,
                       int x, int y, int d, int halfBlock) {
    double sumL = 0.0, sumR = 0.0;
    double sumL2 = 0.0, sumR2 = 0.0;
    double sumLR = 0.0;
    int n = (2 * halfBlock + 1) * (2 * halfBlock + 1);

    for (int wy = -halfBlock; wy <= halfBlock; ++wy) {
        const uchar* leftPtr  = leftGray.ptr<uchar>(y + wy);
        const uchar* rightPtr = rightGray.ptr<uchar>(y + wy);

        for (int wx = -halfBlock; wx <= halfBlock; ++wx) {
            double lVal = static_cast<double>(leftPtr[x + wx]);
            double rVal = static_cast<double>(rightPtr[x + wx - d]);

            sumL  += lVal;
            sumR  += rVal;
            sumL2 += lVal * lVal;
            sumR2 += rVal * rVal;
            sumLR += lVal * rVal;
        }
    }

    double numerator = n * sumLR - sumL * sumR;
    double varL = n * sumL2 - sumL * sumL;
    double varR = n * sumR2 - sumR * sumR;
    double denom = sqrt(max(0.0, varL * varR));

    // Tamamen düz/dokusuz (varyansı sıfır) bloklarda nötr maliyet (1.0) döndür
    if (denom < 1e-6) {
        return 1.0;
    }

    double zncc = numerator / denom; // [-1.0, +1.0] aralığında korelasyon
    zncc = max(-1.0, min(1.0, zncc));

    // Maliyet minimizasyonuna uyum için [0.0, 2.0] aralığına çevir (0.0 = tam eşleşme)
    return 1.0 - zncc;
}

// =========================================================================
// FONKSİYON POINTER KULLANAN GENEL STEREO BLOK EŞLEŞTİRME MOTORU
// =========================================================================
Mat runStereoBlockMatching(const Mat& leftGray, const Mat& rightGray,
                           SimilarityMetricFunc similarityFunc,
                           int numDisparities = 80, int blockSize = 11,
                           double uniquenessRatio = 10.0) {
    int rows = leftGray.rows;
    int cols = leftGray.cols;
    int halfBlock = blockSize / 2;

    Mat rawDisparity = Mat::zeros(rows, cols, CV_8UC1);
    vector<double> costs(numDisparities, DBL_MAX);

    for (int y = halfBlock; y < rows - halfBlock; ++y) {
        uchar* dispRowPtr = rawDisparity.ptr<uchar>(y);

        for (int x = halfBlock; x < cols - halfBlock; ++x) {
            int maxSearchD = min(numDisparities - 1, x - halfBlock);
            if (maxSearchD <= 1) continue;

            double minCost = DBL_MAX;
            int bestD = 0;

            // Epipolar çizgi boyunca fonksiyon pointer üzerinden maliyet hesapla
            for (int d = 0; d <= maxSearchD; ++d) {
                double cost = similarityFunc(leftGray, rightGray, x, y, d, halfBlock);
                costs[d] = cost;

                if (cost < minCost) {
                    minCost = cost;
                    bestD = d;
                }
            }

            // Uniqueness (Tekillik) Kontrolü: belirsiz düz bölgeleri ele
            double secondMinCost = DBL_MAX;
            for (int d = 0; d <= maxSearchD; ++d) {
                if (abs(d - bestD) > 1 && costs[d] < secondMinCost) {
                    secondMinCost = costs[d];
                }
            }

            double thresholdMargin = minCost * (uniquenessRatio / 100.0);
            if (secondMinCost < DBL_MAX && secondMinCost > minCost + thresholdMargin) {
                dispRowPtr[x] = static_cast<uchar>(bestD);
            } else {
                dispRowPtr[x] = 0;
            }
        }
    }

    return rawDisparity;
}

int main() {
    // 1. Sol ve sağ stereo görüntü çiftini oku
    Mat leftGray  = imread("input_images/left.jpg", IMREAD_GRAYSCALE);
    Mat rightGray = imread("input_images/right.jpg", IMREAD_GRAYSCALE);

    if (leftGray.empty() || rightGray.empty()) {
        cout << "Hata: left.jpg veya right.jpg okunamadi!" << endl;
        return -1;
    }

    int numDisparities     = 80;
    int blockSize          = 11;
    double uniquenessRatio = 10.0;

    // 2. Fonksiyon Pointer'larını içeren test listesi
    vector<MetricExperiment> experiments = {
        {"SAD",  "Sum of Absolute Differences",       &computeSAD,      "output_images/1_sad_gray.jpg",  "output_images/2_sad_color.jpg"},
        {"SSD",  "Sum of Squared Differences",        &computeSSD,      "output_images/3_ssd_gray.jpg",  "output_images/4_ssd_color.jpg"},
        {"ZNCC", "Zero-Normalized Cross-Correlation", &computeZNCCCost, "output_images/5_zncc_gray.jpg", "output_images/6_zncc_color.jpg"}
    };

    vector<Mat> coloredMaps;
    long long totalPixels = static_cast<long long>(leftGray.rows) * leftGray.cols;

    cout << "==========================================================================================" << endl;
    cout << "STEREO BLOK BENZERLIK OLCUTLERI (SAD, SSD, ZNCC) PERFORMANS VE KALITE RAPORU" << endl;
    cout << "Goruntu Boyutu: " << leftGray.cols << " x " << leftGray.rows
         << " | Blok Boyutu: " << blockSize << "x" << blockSize
         << " | Max Disparity: " << (numDisparities - 1) << " px" << endl;
    cout << "==========================================================================================" << endl;
    cout << left << setw(8)  << "Yontem"
         << " | " << setw(15) << "Sure (ms)"
         << " | " << setw(18) << "Gecerli Piksel"
         << " | " << setw(16) << "Ort. Kayma (px)"
         << " | " << "Max Kayma (px)" << endl;
    cout << "------------------------------------------------------------------------------------------" << endl;

    // 3. Her yöntemi fonksiyon pointer'ı üzerinden çalıştır, ölç ve kaydet
    for (const auto& exp : experiments) {
        auto tStart = chrono::high_resolution_clock::now();
        Mat rawDisp = runStereoBlockMatching(leftGray, rightGray, exp.metricPtr,
                                             numDisparities, blockSize, uniquenessRatio);
        auto tEnd = chrono::high_resolution_clock::now();
        double elapsedMs = chrono::duration<double, milli>(tEnd - tStart).count();

        // Görselleştirme ve istatistik hesabı
        Mat normDisp = Mat::zeros(rawDisp.size(), CV_8UC1);
        long long validCount = 0;
        double sumDisp = 0.0;
        int maxDisp = 0;

        for (int r = 0; r < rawDisp.rows; ++r) {
            for (int c = 0; c < rawDisp.cols; ++c) {
                uchar d = rawDisp.at<uchar>(r, c);
                if (d > 0) {
                    validCount++;
                    sumDisp += d;
                    if (d > maxDisp) maxDisp = d;

                    int scaled = static_cast<int>((static_cast<double>(d) / (numDisparities - 1)) * 255.0);
                    normDisp.at<uchar>(r, c) = static_cast<uchar>(min(255, max(0, scaled)));
                }
            }
        }

        Mat colorDisp;
        applyColorMap(normDisp, colorDisp, COLORMAP_JET);
        coloredMaps.push_back(colorDisp);

        imwrite(exp.grayOutputPath, normDisp);
        imwrite(exp.colorOutputPath, colorDisp);

        double validPercent = (100.0 * validCount) / totalPixels;
        double meanDisp = (validCount > 0) ? (sumDisp / validCount) : 0.0;

        cout << left << setw(8) << exp.codeName
             << " | " << fixed << setprecision(2) << setw(15) << elapsedMs
             << " | %" << setw(17) << validPercent
             << " | " << setw(16) << meanDisp
             << " | " << maxDisp << endl;
    }

    // 4. Üç yöntemin renkli fark haritasını tek görselde yan yana birleştir (SAD | SSD | ZNCC)
    Mat combinedComparison;
    hconcat(coloredMaps, combinedComparison);
    imwrite("output_images/7_karsilastirma_sad_ssd_zncc.jpg", combinedComparison);

    cout << "==========================================================================================" << endl;
    cout << "Tum fark haritalari ve yan yana karsilastirma gorseli output_images klasorune kaydedildi." << endl;

    return 0;
}