#include <iostream>
#include <vector>
#include <chrono>
#include <iomanip>
#include <algorithm>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

// CV_16S formatındaki ham disparity matrisini görselleştirme için 0-255 aralığına çevirir
Mat convertDisparityToUint8(const Mat& disp16S, int numDisparities) {
    Mat disp8U = Mat::zeros(disp16S.size(), CV_8UC1);
    double maxScaledDisp = numDisparities * 16.0; // OpenCV disparity değerlerini 16 ile ölçekler

    for (int r = 0; r < disp16S.rows; ++r) {
        for (int c = 0; c < disp16S.cols; ++c) {
            short rawVal = disp16S.at<short>(r, c);
            if (rawVal > 0) {
                double normVal = (static_cast<double>(rawVal) / maxScaledDisp) * 255.0;
                disp8U.at<uchar>(r, c) = static_cast<uchar>(min(255.0, max(0.0, normVal)));
            }
        }
    }
    return disp8U;
}

// Disparity istatistiklerini (geçerli piksel oranı, min/max/ortalama piksel kayması) raporlar
void printDisparityStats(const string& methodName, const Mat& disp16S, double elapsedMs) {
    long long validCount = 0;
    long long totalPixels = static_cast<long long>(disp16S.rows) * disp16S.cols;
    double sumDisp = 0.0;
    double minDisp = 1e9;
    double maxDisp = 0.0;

    for (int r = 0; r < disp16S.rows; ++r) {
        for (int c = 0; c < disp16S.cols; ++c) {
            short rawVal = disp16S.at<short>(r, c);
            if (rawVal > 0) {
                double trueDisp = rawVal / 16.0; // Gerçek piksel cinsinden kayma miktarı
                sumDisp += trueDisp;
                validCount++;
                if (trueDisp < minDisp) minDisp = trueDisp;
                if (trueDisp > maxDisp) maxDisp = trueDisp;
            }
        }
    }

    double validRatio = (100.0 * validCount) / totalPixels;
    double meanDisp = (validCount > 0) ? (sumDisp / validCount) : 0.0;
    if (validCount == 0) minDisp = 0.0;

    cout << left << setw(14) << methodName
         << " | Sure: " << fixed << setprecision(2) << setw(6) << elapsedMs << " ms"
         << " | Gecerli Piksel: %" << setw(5) << validRatio
         << " | Min: " << setw(5) << minDisp << " px"
         << " | Max: " << setw(6) << maxDisp << " px"
         << " | Ort: " << setw(5) << meanDisp << " px" << endl;
}

int main() {
    // 1. Sol ve sağ stereo görüntü çiftini gri tonlamalı olarak oku
    Mat leftGray  = imread("input_images/left.jpg", IMREAD_GRAYSCALE);
    Mat rightGray = imread("input_images/right.jpg", IMREAD_GRAYSCALE);

    if (leftGray.empty() || rightGray.empty()) {
        cout << "Hata: left.jpg veya right.jpg okunamadi!" << endl;
        return -1;
    }

    // Ortak parametreler: numDisparities 16'nın katı olmalıdır
    int minDisparity   = 0;
    int numDisparities = 128;

    // =========================================================================
    // 2. YÖNTEM 1: StereoBM (Stereo Block Matching)
    // =========================================================================
    int bmBlockSize = 15; // Tek sayı olmalıdır (5 - 255 arası)
    Ptr<StereoBM> stereoBM = StereoBM::create(numDisparities, bmBlockSize);
    stereoBM->setPreFilterCap(31);
    stereoBM->setUniquenessRatio(15);
    stereoBM->setSpeckleWindowSize(100);
    stereoBM->setSpeckleRange(32);

    Mat dispBM16S;
    auto t1 = chrono::high_resolution_clock::now();
    stereoBM->compute(leftGray, rightGray, dispBM16S);
    auto t2 = chrono::high_resolution_clock::now();
    double msBM = chrono::duration<double, milli>(t2 - t1).count();

    Mat dispBMGray = convertDisparityToUint8(dispBM16S, numDisparities);
    Mat dispBMColor;
    applyColorMap(dispBMGray, dispBMColor, COLORMAP_JET);

    // =========================================================================
    // 3. YÖNTEM 2: StereoSGBM (Stereo Semi-Global Block Matching)
    // =========================================================================
    int sgbmBlockSize = 5;
    int channels      = 1;
    int P1 = 8  * channels * sgbmBlockSize * sgbmBlockSize; // Küçük kayma değişimi cezası
    int P2 = 32 * channels * sgbmBlockSize * sgbmBlockSize; // Büyük kenar sıçraması cezası

    Ptr<StereoSGBM> stereoSGBM = StereoSGBM::create(
        minDisparity,
        numDisparities,
        sgbmBlockSize,
        P1,
        P2,
        1,                              // disp12MaxDiff (Sol-sağ tutarlılık kontrolü)
        63,                             // preFilterCap
        10,                             // uniquenessRatio
        100,                            // speckleWindowSize
        32,                             // speckleRange
        StereoSGBM::MODE_SGBM_3WAY      // Çok yönlü dinamik programlama modu
    );

    Mat dispSGBM16S;
    auto t3 = chrono::high_resolution_clock::now();
    stereoSGBM->compute(leftGray, rightGray, dispSGBM16S);
    auto t4 = chrono::high_resolution_clock::now();
    double msSGBM = chrono::duration<double, milli>(t4 - t3).count();

    Mat dispSGBMGray = convertDisparityToUint8(dispSGBM16S, numDisparities);
    Mat dispSGBMColor;
    applyColorMap(dispSGBMGray, dispSGBMColor, COLORMAP_JET);

    // =========================================================================
    // 4. ÇIKTILARI KAYDET VE RAPORLA
    // =========================================================================
    imwrite("output_images/1_stereobm_gray.jpg", dispBMGray);
    imwrite("output_images/2_stereobm_color.jpg", dispBMColor);
    imwrite("output_images/3_stereosgbm_gray.jpg", dispSGBMGray);
    imwrite("output_images/4_stereosgbm_color.jpg", dispSGBMColor);

    Mat sideBySide;
    hconcat(vector<Mat>{dispBMColor, dispSGBMColor}, sideBySide);
    imwrite("output_images/5_karsilastirma_bm_vs_sgbm.jpg", sideBySide);

    cout << "====================================================================================" << endl;
    cout << "STEREO ESLESTIRME VE FARK HARITASI (DISPARITY MAP) ANALIZ RAPORU" << endl;
    cout << "Goruntu Boyutu: " << leftGray.cols << " x " << leftGray.rows << endl;
    cout << "====================================================================================" << endl;
    printDisparityStats("StereoBM", dispBM16S, msBM);
    printDisparityStats("StereoSGBM", dispSGBM16S, msSGBM);
    cout << "====================================================================================" << endl;
    cout << "Tum fark haritalari output_images klasorune kaydedildi." << endl;

    return 0;
}