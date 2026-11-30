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

// 1. Manuel 2B Gauss Çekirdeği Oluşturma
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

    for (int r = 0; r < kSize; ++r) {
        for (int c = 0; c < kSize; ++c) {
            kernel[r][c] /= sum;
        }
    }

    return kernel;
}

// 2. Manuel 7x7 Laplacian of Gaussian (LoG) Çekirdeği Oluşturma
vector<vector<double>> createLoGKernel(int kSize, double sigma) {
    vector<vector<double>> kernel(kSize, vector<double>(kSize, 0.0));
    int half = kSize / 2;
    double sigma2 = sigma * sigma;
    double sigma4 = sigma2 * sigma2;
    double sum = 0.0;

    for (int r = -half; r <= half; ++r) {
        for (int c = -half; c <= half; ++c) {
            double r2 = r * r + c * c;
            double term = 1.0 - (r2 / (2.0 * sigma2));
            double val = -(1.0 / (PI * sigma4)) * term * exp(-r2 / (2.0 * sigma2));
            kernel[r + half][c + half] = val;
            sum += val;
        }
    }

    // Sonlu pencere kesilmesini telafi etmek için ortalamayı çıkar (Zero-Sum = 0)
    double mean = sum / (kSize * kSize);
    double posSum = 0.0;
    for (int r = 0; r < kSize; ++r) {
        for (int c = 0; c < kSize; ++c) {
            kernel[r][c] -= mean;
            if (kernel[r][c] > 0.0) {
                posSum += kernel[r][c];
            }
        }
    }

    // 3x3 Laplacian ile aynı kontrast ölçeğinde kıyaslayabilmek için pozitif toplamı 4.0'a ölçekle
    double scale = 4.0 / posSum;
    for (int r = 0; r < kSize; ++r) {
        for (int c = 0; c < kSize; ++c) {
            kernel[r][c] *= scale;
        }
    }

    return kernel;
}

// 3. Manuel 2B Konvolüsyon Fonksiyonu (Hazır filter2D kullanmadan)
Mat manualConvolve2D(const Mat& src, const vector<vector<double>>& kernel) {
    int rows = src.rows;
    int cols = src.cols;
    int kSize = static_cast<int>(kernel.size());
    int half = kSize / 2;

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

// 4. Gradyan Büyüklüğü: G = sqrt(Gx^2 + Gy^2)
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

// 5. Görselleştirme için [0, 255] CV_8UC1 dönüşümü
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

int main() {
    Mat img = imread("input_images/images5.jpg", IMREAD_GRAYSCALE);
    if (img.empty()) {
        cout << "Goruntu okunamadi!" << endl;
        return -1;
    }

    Mat imgDouble = Mat::zeros(img.size(), CV_64F);
    for (int r = 0; r < img.rows; ++r) {
        for (int c = 0; c < img.cols; ++c) {
            imgDouble.at<double>(r, c) = static_cast<double>(img.at<uchar>(r, c));
        }
    }

    // Çekirdek tanımları
    auto logKernel7x7 = createLoGKernel(7, 1.0);
    auto gaussKernel  = createGaussianKernel(3, 1.0);

    vector<vector<double>> prewittX = {{-1, 0, 1}, {-1, 0, 1}, {-1, 0, 1}};
    vector<vector<double>> prewittY = {{-1, -1, -1}, {0, 0, 0}, {1, 1, 1}};
    vector<vector<double>> sobelX   = {{-1, 0, 1}, {-2, 0, 2}, {-1, 0, 1}};
    vector<vector<double>> sobelY   = {{-1, -2, -1}, {0, 0, 0}, {1, 2, 1}};
    vector<vector<double>> laplace4 = {{0, 1, 0}, {1, -4, 1}, {0, 1, 0}};

    // Oluşturulan 7x7 LoG çekirdeğini terminale yazdır
    cout << "=== 7x7 LoG CEKIRDEGI (sigma = 1.0) ===" << endl;
    cout << fixed << setprecision(3);
    for (const auto& row : logKernel7x7) {
        for (double v : row) cout << setw(7) << v << " ";
        cout << endl;
    }
    cout << endl;

    // --- 1. 7x7 LoG (Tek Adımda) ---
    auto t1 = chrono::high_resolution_clock::now();
    Mat logOut = manualConvolve2D(imgDouble, logKernel7x7);
    auto t2 = chrono::high_resolution_clock::now();
    double msLoG = chrono::duration<double, milli>(t2 - t1).count();
    imwrite("output_images/hafta4_gorev6_log_7x7.jpg", toUint8Image(logOut, true));

    // --- 2. Gauss Filtresi Uygulanmış Ara Görüntü ---
    auto tg1 = chrono::high_resolution_clock::now();
    Mat smoothed = manualConvolve2D(imgDouble, gaussKernel);
    auto tg2 = chrono::high_resolution_clock::now();
    double msGauss = chrono::duration<double, milli>(tg2 - tg1).count();

    // --- 3. Prewitt (Gauss'suz vs Gauss'lu) ---
    auto tp1 = chrono::high_resolution_clock::now();
    Mat prewittRaw = computeGradientMagnitude(manualConvolve2D(imgDouble, prewittX),
                                              manualConvolve2D(imgDouble, prewittY));
    auto tp2 = chrono::high_resolution_clock::now();
    double msPrewittRaw = chrono::duration<double, milli>(tp2 - tp1).count();
    imwrite("output_images/hafta4_gorev6_prewitt_raw.jpg", toUint8Image(prewittRaw, false));

    auto tp3 = chrono::high_resolution_clock::now();
    Mat prewittGauss = computeGradientMagnitude(manualConvolve2D(smoothed, prewittX),
                                                manualConvolve2D(smoothed, prewittY));
    auto tp4 = chrono::high_resolution_clock::now();
    double msPrewittGauss = msGauss + chrono::duration<double, milli>(tp4 - tp3).count();
    imwrite("output_images/hafta4_gorev6_prewitt_gauss.jpg", toUint8Image(prewittGauss, false));

    // --- 4. Sobel (Gauss'suz vs Gauss'lu) ---
    auto ts1 = chrono::high_resolution_clock::now();
    Mat sobelRaw = computeGradientMagnitude(manualConvolve2D(imgDouble, sobelX),
                                            manualConvolve2D(imgDouble, sobelY));
    auto ts2 = chrono::high_resolution_clock::now();
    double msSobelRaw = chrono::duration<double, milli>(ts2 - ts1).count();
    imwrite("output_images/hafta4_gorev6_sobel_raw.jpg", toUint8Image(sobelRaw, false));

    auto ts3 = chrono::high_resolution_clock::now();
    Mat sobelGauss = computeGradientMagnitude(manualConvolve2D(smoothed, sobelX),
                                              manualConvolve2D(smoothed, sobelY));
    auto ts4 = chrono::high_resolution_clock::now();
    double msSobelGauss = msGauss + chrono::duration<double, milli>(ts4 - ts3).count();
    imwrite("output_images/hafta4_gorev6_sobel_gauss.jpg", toUint8Image(sobelGauss, false));

    // --- 5. 3x3 Laplacian (Gauss'suz vs Gauss'lu) ---
    auto tl1 = chrono::high_resolution_clock::now();
    Mat laplaceRaw = manualConvolve2D(imgDouble, laplace4);
    auto tl2 = chrono::high_resolution_clock::now();
    double msLaplaceRaw = chrono::duration<double, milli>(tl2 - tl1).count();
    imwrite("output_images/hafta4_gorev6_laplacian_raw.jpg", toUint8Image(laplaceRaw, true));

    auto tl3 = chrono::high_resolution_clock::now();
    Mat laplaceGauss = manualConvolve2D(smoothed, laplace4);
    auto tl4 = chrono::high_resolution_clock::now();
    double msLaplaceGauss = msGauss + chrono::duration<double, milli>(tl4 - tl3).count();
    imwrite("output_images/hafta4_gorev6_laplacian_gauss.jpg", toUint8Image(laplaceGauss, true));

    cout << "=== CALISMA SURELERI (ms) ===" << endl;
    cout << "7x7 LoG (Tek Adim)       : " << msLoG << " ms" << endl;
    cout << "3x3 Prewitt (Gauss'suz)  : " << msPrewittRaw << " ms" << endl;
    cout << "3x3 Prewitt (Gauss'lu)   : " << msPrewittGauss << " ms" << endl;
    cout << "3x3 Sobel   (Gauss'suz)  : " << msSobelRaw << " ms" << endl;
    cout << "3x3 Sobel   (Gauss'lu)   : " << msSobelGauss << " ms" << endl;
    cout << "3x3 Laplace (Gauss'suz)  : " << msLaplaceRaw << " ms" << endl;
    cout << "3x3 Laplace (Gauss'lu)   : " << msLaplaceGauss << " ms" << endl;

    return 0;
}