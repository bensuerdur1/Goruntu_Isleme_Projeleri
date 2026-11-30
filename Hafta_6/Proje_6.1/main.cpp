#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

int main() {
    // 1. Orijinal renkli görüntüyü oku (Doğruları renkli çizmek için)
    Mat colorImg = imread("input_images/images5.jpg", IMREAD_COLOR);
    if (colorImg.empty()) {
        cout << "Goruntu okunamadi!" << endl;
        return -1;
    }

    // Gri tonlamaya dönüştür
    Mat grayImg;
    cvtColor(colorImg, grayImg, COLOR_BGR2GRAY);

    // 2. ADIM: Canny ile kenarları bul
    Mat blurredImg, cannyEdges;
    GaussianBlur(grayImg, blurredImg, Size(3, 3), 1.0);
    Canny(blurredImg, cannyEdges, 50, 150);
    imwrite("output_images/1_canny_edges.jpg", cannyEdges);

    // 3. ADIM: Kenar görüntüsünü 3x3 Median filtreden geçir
    Mat medianEdges;
    medianBlur(cannyEdges, medianEdges, 3);
    imwrite("output_images/2_median_filtered_edges.jpg", medianEdges);

    // =========================================================================
    // 4A. TEST 1: Standart Hough Transform (cv::HoughLines) -> KIRMIZI RENK
    // =========================================================================
    Mat resultStandard = colorImg.clone();
    vector<Vec2f> linesStandard;

    auto t1 = chrono::high_resolution_clock::now();
    // rho çözünürlüğü: 1 piksel, theta çözünürlüğü: 1 derece (CV_PI/180), eşik: 60 oy
    HoughLines(medianEdges, linesStandard, 1.0, CV_PI / 180.0, 60);
    auto t2 = chrono::high_resolution_clock::now();
    double msStandard = chrono::duration<double, milli>(t2 - t1).count();

    // (rho, theta) polar parametrelerini görüntü üzerinde (x1, y1)-(x2, y2) noktalarına çevir
    double lineLength = max(colorImg.rows, colorImg.cols) * 1.5;
    for (size_t i = 0; i < linesStandard.size(); ++i) {
        float rho = linesStandard[i][0];
        float theta = linesStandard[i][1];

        double a = cos(theta);
        double b = sin(theta);
        double x0 = a * rho;
        double y0 = b * rho;

        Point pt1(cvRound(x0 + lineLength * (-b)), cvRound(y0 + lineLength * (a)));
        Point pt2(cvRound(x0 - lineLength * (-b)), cvRound(y0 - lineLength * (a)));

        // Tespit edilen sonsuz doğruları KIRMIZI (0, 0, 255) renkle çiz
        line(resultStandard, pt1, pt2, Scalar(0, 0, 255), 2, LINE_AA);
    }
    imwrite("output_images/3_hough_standard_red.jpg", resultStandard);

    // =========================================================================
    // 4B. TEST 2: Probabilistic Hough Transform (cv::HoughLinesP) -> YEŞİL RENK
    // =========================================================================
    Mat resultProbabilistic = colorImg.clone();
    vector<Vec4i> linesProbabilistic;

    auto t3 = chrono::high_resolution_clock::now();
    // eşik: 35 oy, minLineLength: 30 piksel, maxLineGap: 10 piksel
    HoughLinesP(medianEdges, linesProbabilistic, 1.0, CV_PI / 180.0, 35, 30, 10);
    auto t4 = chrono::high_resolution_clock::now();
    double msProb = chrono::duration<double, milli>(t4 - t3).count();

    for (size_t i = 0; i < linesProbabilistic.size(); ++i) {
        Vec4i l = linesProbabilistic[i];
        // Tespit edilen sonlu doğru parçalarını YEŞİL (0, 255, 0) renkle çiz
        line(resultProbabilistic, Point(l[0], l[1]), Point(l[2], l[3]), Scalar(0, 255, 0), 2, LINE_AA);
    }
    imwrite("output_images/4_hough_probabilistic_green.jpg", resultProbabilistic);

    // İki sonucu yan yana karşılaştırma görseli olarak da kaydet
    Mat sideBySide;
    hconcat(vector<Mat>{resultStandard, resultProbabilistic}, sideBySide);
    imwrite("output_images/5_comparison_standard_vs_probabilistic.jpg", sideBySide);

    // Terminal Raporu
    cout << "=====================================================================" << endl;
    cout << "CANNY + MEDIAN FILTRE + IKI FARKLI HOUGH LINE TEST RAPORU" << endl;
    cout << "=====================================================================" << endl;
    cout << fixed << setprecision(2);
    cout << "1. cv::HoughLines  (Standart - Kirmizi)    : " << setw(4) << linesStandard.size()
         << " dogru | Sure: " << msStandard << " ms" << endl;
    cout << "2. cv::HoughLinesP (Olasiliksal - Yesil)   : " << setw(4) << linesProbabilistic.size()
         << " dogru | Sure: " << msProb << " ms" << endl;
    cout << "=====================================================================" << endl;
    cout << "Tum ciktilar output_images klasorune kaydedildi:" << endl;
    cout << "- output_images/1_canny_edges.jpg" << endl;
    cout << "- output_images/2_median_filtered_edges.jpg" << endl;
    cout << "- output_images/3_hough_standard_red.jpg" << endl;
    cout << "- output_images/4_hough_probabilistic_green.jpg" << endl;
    cout << "- output_images/5_comparison_standard_vs_probabilistic.jpg" << endl;

    return 0;
}