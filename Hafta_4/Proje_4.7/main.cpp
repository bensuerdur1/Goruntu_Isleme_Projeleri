#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

const double PI = 3.14159265358979323846;

// Manuel 2B Gauss Çekirdeği
vector<vector<double>> createGaussianKernel(int kSize, double sigma) {
    vector<vector<double>> kernel(kSize, vector<double>(kSize, 0.0));
    int half = kSize / 2;
    double sum = 0.0;

    for (int r = -half; r <= half; ++r) {
        for (int c = -half; c <= half; ++c) {
            double val = exp(-(r * r + c * c) / (2.0 * sigma * sigma)) / (2.0 * PI * sigma * sigma);
            kernel[r + half][c + half] = val;
            sum += val;
        }
    }
    for (int r = 0; r < kSize; ++r)
        for (int c = 0; c < kSize; ++c)
            kernel[r][c] /= sum;

    return kernel;
}

// Manuel 7x7 LoG Çekirdeği
vector<vector<double>> createLoGKernel(int kSize, double sigma) {
    vector<vector<double>> kernel(kSize, vector<double>(kSize, 0.0));
    int half = kSize / 2;
    double sigma2 = sigma * sigma;
    double sigma4 = sigma2 * sigma2;
    double sum = 0.0;

    for (int r = -half; r <= half; ++r) {
        for (int c = -half; c <= half; ++c) {
            double r2 = r * r + c * c;
            double val = -(1.0 / (PI * sigma4)) * (1.0 - r2 / (2.0 * sigma2)) * exp(-r2 / (2.0 * sigma2));
            kernel[r + half][c + half] = val;
            sum += val;
        }
    }

    double mean = sum / (kSize * kSize);
    double posSum = 0.0;
    for (int r = 0; r < kSize; ++r) {
        for (int c = 0; c < kSize; ++c) {
            kernel[r][c] -= mean;
            if (kernel[r][c] > 0.0) posSum += kernel[r][c];
        }
    }

    double scale = 4.0 / posSum;
    for (int r = 0; r < kSize; ++r)
        for (int c = 0; c < kSize; ++c)
            kernel[r][c] *= scale;

    return kernel;
}

// Manuel 2B Konvolüsyon
Mat manualConvolve2D(const Mat& src, const vector<vector<double>>& kernel) {
    int rows = src.rows;
    int cols = src.cols;
    int half = static_cast<int>(kernel.size()) / 2;
    Mat dst = Mat::zeros(rows, cols, CV_64F);

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            double acc = 0.0;
            for (int kr = -half; kr <= half; ++kr) {
                for (int kc = -half; kc <= half; ++kc) {
                    int nr = max(0, min(rows - 1, r + kr));
                    int nc = max(0, min(cols - 1, c + kc));
                    acc += src.at<double>(nr, nc) * kernel[kr + half][kc + half];
                }
            }
            dst.at<double>(r, c) = acc;
        }
    }
    return dst;
}

Mat computeGradientMagnitude(const Mat& gx, const Mat& gy) {
    Mat mag = Mat::zeros(gx.size(), CV_64F);
    for (int r = 0; r < gx.rows; ++r) {
        for (int c = 0; c < gx.cols; ++c) {
            double vx = gx.at<double>(r, c);
            double vy = gy.at<double>(r, c);
            mag.at<double>(r, c) = sqrt(vx * vx + vy * vy);
        }
    }
    return mag;
}

Mat toUint8Image(const Mat& src, bool takeAbsolute) {
    Mat out = Mat::zeros(src.size(), CV_8UC1);
    for (int r = 0; r < src.rows; ++r) {
        for (int c = 0; c < src.cols; ++c) {
            double val = takeAbsolute ? abs(src.at<double>(r, c)) : src.at<double>(r, c);
            val = max(0.0, min(255.0, val));
            out.at<uchar>(r, c) = static_cast<uchar>(round(val));
        }
    }
    return out;
}

// Kenar yoğunluğu ölçümü (Eşik üstü piksel yüzdesi)
double computeEdgeDensity(const Mat& edgeImg, uchar thresholdVal) {
    int edgeCount = 0;
    int total = edgeImg.rows * edgeImg.cols;
    for (int r = 0; r < edgeImg.rows; ++r)
        for (int c = 0; c < edgeImg.cols; ++c)
            if (edgeImg.at<uchar>(r, c) >= thresholdVal) edgeCount++;
    return (100.0 * edgeCount) / total;
}

int main() {
    Mat img = imread("input_images/images5.jpg", IMREAD_GRAYSCALE);
    if (img.empty()) {
        cout << "Goruntu okunamadi!" << endl;
        return -1;
    }

    // --- 1. OPENCV CANNY KENAR TESPİTİ (Gauss + Canny) ---
    auto tc1 = chrono::high_resolution_clock::now();
    Mat blurredCV, cannyEdges;
    GaussianBlur(img, blurredCV, Size(3, 3), 1.0);
    Canny(blurredCV, cannyEdges, 50, 150);
    auto tc2 = chrono::high_resolution_clock::now();
    double msCanny = chrono::duration<double, milli>(tc2 - tc1).count();
    imwrite("output_images/hafta4_gorev7_canny.jpg", cannyEdges);

    // Kıyaslama için diğer algoritmaları hazırla
    Mat imgDouble = Mat::zeros(img.size(), CV_64F);
    for (int r = 0; r < img.rows; ++r)
        for (int c = 0; c < img.cols; ++c)
            imgDouble.at<double>(r, c) = static_cast<double>(img.at<uchar>(r, c));

    auto gaussKernel  = createGaussianKernel(3, 1.0);
    auto logKernel7x7 = createLoGKernel(7, 1.0);
    vector<vector<double>> prewittX = {{-1, 0, 1}, {-1, 0, 1}, {-1, 0, 1}};
    vector<vector<double>> prewittY = {{-1, -1, -1}, {0, 0, 0}, {1, 1, 1}};
    vector<vector<double>> sobelX   = {{-1, 0, 1}, {-2, 0, 2}, {-1, 0, 1}};
    vector<vector<double>> sobelY   = {{-1, -2, -1}, {0, 0, 0}, {1, 2, 1}};

    // --- 2. MANUEL GAUSS + PREWITT ---
    auto tp1 = chrono::high_resolution_clock::now();
    Mat smoothed = manualConvolve2D(imgDouble, gaussKernel);
    Mat prewittMag = computeGradientMagnitude(manualConvolve2D(smoothed, prewittX),
                                              manualConvolve2D(smoothed, prewittY));
    Mat prewittOut = toUint8Image(prewittMag, false);
    auto tp2 = chrono::high_resolution_clock::now();
    double msPrewitt = chrono::duration<double, milli>(tp2 - tp1).count();
    imwrite("output_images/hafta4_gorev7_prewitt.jpg", prewittOut);

    // --- 3. MANUEL GAUSS + SOBEL ---
    auto ts1 = chrono::high_resolution_clock::now();
    Mat smoothedS = manualConvolve2D(imgDouble, gaussKernel);
    Mat sobelMag = computeGradientMagnitude(manualConvolve2D(smoothedS, sobelX),
                                            manualConvolve2D(smoothedS, sobelY));
    Mat sobelOut = toUint8Image(sobelMag, false);
    auto ts2 = chrono::high_resolution_clock::now();
    double msSobel = chrono::duration<double, milli>(ts2 - ts1).count();
    imwrite("output_images/hafta4_gorev7_sobel.jpg", sobelOut);

    // --- 4. MANUEL 7x7 LoG ---
    auto tl1 = chrono::high_resolution_clock::now();
    Mat logMag = manualConvolve2D(imgDouble, logKernel7x7);
    Mat logOut = toUint8Image(logMag, true);
    auto tl2 = chrono::high_resolution_clock::now();
    double msLoG = chrono::duration<double, milli>(tl2 - tl1).count();
    imwrite("output_images/hafta4_gorev7_log_7x7.jpg", logOut);

    // --- SONUÇ RAPORU ---
    cout << fixed << setprecision(2);
    cout << "=== ALGORITMA PERFORMANS VE KENAR YOGUNLUGU KIYASLAMASI ===" << endl;
    cout << "1. OpenCV Canny (50, 150) : " << setw(7) << msCanny   << " ms | Kenar Piksel Orani: %" << computeEdgeDensity(cannyEdges, 128) << endl;
    cout << "2. Manuel Gauss + Prewitt : " << setw(7) << msPrewitt << " ms | Kenar Piksel Orani: %" << computeEdgeDensity(prewittOut, 50) << endl;
    cout << "3. Manuel Gauss + Sobel   : " << setw(7) << msSobel   << " ms | Kenar Piksel Orani: %" << computeEdgeDensity(sobelOut, 50)   << endl;
    cout << "4. Manuel 7x7 LoG         : " << setw(7) << msLoG     << " ms | Kenar Piksel Orani: %" << computeEdgeDensity(logOut, 50)     << endl;

    return 0;
}