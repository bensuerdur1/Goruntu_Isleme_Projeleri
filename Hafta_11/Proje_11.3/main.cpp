#include <iostream>
#include <cmath>
#include <limits>
#include <chrono>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

// 3 yöntemin de uyacağı ortak Fonksiyon Pointer (Function Pointer) tanımı
// Parametreler: sol resim, sağ resim, satır(r), sütun(c), kayma(d), yarı-blok(half)
typedef double (*SimilarityFunc)(const Mat&, const Mat&, int, int, int, int);

// 1. SAD (Sum of Absolute Differences) - Küçük olan daha iyi (Minimize)
double computeSAD(const Mat& leftImg, const Mat& rightImg, int r, int c, int d, int half) {
    double sad = 0.0;
    for (int dr = -half; dr <= half; ++dr) {
        for (int dc = -half; dc <= half; ++dc) {
            double leftVal  = leftImg.at<uchar>(r + dr, c + dc);
            double rightVal = rightImg.at<uchar>(r + dr, c - d + dc);
            sad += abs(leftVal - rightVal);
        }
    }
    return sad;
}

// 2. SSD (Sum of Squared Differences) - Küçük olan daha iyi (Minimize)
double computeSSD(const Mat& leftImg, const Mat& rightImg, int r, int c, int d, int half) {
    double ssd = 0.0;
    for (int dr = -half; dr <= half; ++dr) {
        for (int dc = -half; dc <= half; ++dc) {
            double diff = static_cast<double>(leftImg.at<uchar>(r + dr, c + dc)) -
                          static_cast<double>(rightImg.at<uchar>(r + dr, c - d + dc));
            ssd += diff * diff;
        }
    }
    return ssd;
}

// 3. ZNCC (Zero-Mean Normalized Cross-Correlation) - Büyük olan daha iyi (Maximize, [-1, 1])
double computeZNCC(const Mat& leftImg, const Mat& rightImg, int r, int c, int d, int half) {
    int count = (2 * half + 1) * (2 * half + 1);
    double sumL = 0.0, sumR = 0.0;

    // 1. Adım: Blokların ortalamalarını (mean) hesapla
    for (int dr = -half; dr <= half; ++dr) {
        for (int dc = -half; dc <= half; ++dc) {
            sumL += leftImg.at<uchar>(r + dr, c + dc);
            sumR += rightImg.at<uchar>(r + dr, c - d + dc);
        }
    }
    double meanL = sumL / count;
    double meanR = sumR / count;

    // 2. Adım: Pay ve paydayı hesapla
    double num = 0.0, denomL = 0.0, denomR = 0.0;
    for (int dr = -half; dr <= half; ++dr) {
        for (int dc = -half; dc <= half; ++dc) {
            double diffL = leftImg.at<uchar>(r + dr, c + dc) - meanL;
            double diffR = rightImg.at<uchar>(r + dr, c - d + dc) - meanR;
            num    += diffL * diffR;
            denomL += diffL * diffL;
            denomR += diffR * diffR;
        }
    }

    double denom = sqrt(denomL * denomR);
    if (denom < 1e-6) return 0.0; // Sıfıra bölünme (düz yüzey) koruması
    return num / denom;
}

// Fonksiyon Pointer kullanan genel Stereo Block Matching fonksiyonu
Mat customStereoBM(const Mat& leftImg, const Mat& rightImg,
                   int blockSize, int maxDisparity,
                   SimilarityFunc metricFunc, bool minimize) {
    int rows = leftImg.rows;
    int cols = leftImg.cols;
    int half = blockSize / 2;

    Mat disparityMap = Mat::zeros(rows, cols, CV_8UC1);

    for (int r = half; r < rows - half; ++r) {
        for (int c = half; c < cols - half; ++c) {
            double bestScore = minimize ? numeric_limits<double>::max()
                                        : numeric_limits<double>::lowest();
            int bestDisparity = 0;

            for (int d = 0; d < maxDisparity; ++d) {
                if (c - d - half < 0) break;

                // Fonksiyon pointer'ı üzerinden seçili metriği çağır
                double score = metricFunc(leftImg, rightImg, r, c, d, half);

                if ((minimize && score < bestScore) || (!minimize && score > bestScore)) {
                    bestScore = score;
                    bestDisparity = d;
                }
            }

            disparityMap.at<uchar>(r, c) = static_cast<uchar>((bestDisparity * 255) / maxDisparity);
        }
    }

    return disparityMap;
}

int main() {
    Mat leftImg  = imread("input_images/left.jpg", IMREAD_GRAYSCALE);
    Mat rightImg = imread("input_images/right.jpg", IMREAD_GRAYSCALE);

    if (leftImg.empty() || rightImg.empty()) {
        cout << "Goruntuler okunamadi!" << endl;
        return -1;
    }

    // ZNCC dahil 3 yöntemin makul sürede tamamlanması için görüntüyü küçült
    if (leftImg.cols > 400) {
        resize(leftImg, leftImg, Size(), 0.35, 0.35);
        resize(rightImg, rightImg, Size(), 0.35, 0.35);
    }

    int blockSize = 9;
    int maxDisparity = 48;

    // --- 1. SAD TESTİ ---
    auto t1 = chrono::high_resolution_clock::now();
    Mat dispSAD = customStereoBM(leftImg, rightImg, blockSize, maxDisparity, computeSAD, true);
    auto t2 = chrono::high_resolution_clock::now();
    cout << "SAD suresi  : " << chrono::duration_cast<chrono::milliseconds>(t2 - t1).count() << " ms" << endl;
    imwrite("output_images/disparity_SAD.jpg", dispSAD);

    // --- 2. SSD TESTİ ---
    auto t3 = chrono::high_resolution_clock::now();
    Mat dispSSD = customStereoBM(leftImg, rightImg, blockSize, maxDisparity, computeSSD, true);
    auto t4 = chrono::high_resolution_clock::now();
    cout << "SSD suresi  : " << chrono::duration_cast<chrono::milliseconds>(t4 - t3).count() << " ms" << endl;
    imwrite("output_images/disparity_SSD.jpg", dispSSD);

    // --- 3. ZNCC TESTİ ---
    auto t5 = chrono::high_resolution_clock::now();
    Mat dispZNCC = customStereoBM(leftImg, rightImg, blockSize, maxDisparity, computeZNCC, false);
    auto t6 = chrono::high_resolution_clock::now();
    cout << "ZNCC suresi : " << chrono::duration_cast<chrono::milliseconds>(t6 - t5).count() << " ms" << endl;
    imwrite("output_images/disparity_ZNCC.jpg", dispZNCC);

    cout << "Tum yontemler tamamlandi ve output_images klasorune kaydedildi." << endl;
    return 0;
}