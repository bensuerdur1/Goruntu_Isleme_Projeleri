#include <iostream>
#include <vector>
#include <cmath>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

int main() {
    // 1. Orijinal renkli görüntüyü oku (Çemberleri farklı renkle çizmek için)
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

    // 4. ADIM: OpenCV HoughCircles fonksiyonu ile çember tespiti
    vector<Vec3f> circles;
    // Parametreler: (giriş, çıktı vektörü, yöntem, dp, minDist, param1, param2, minRadius, maxRadius)
    HoughCircles(medianEdges, circles, HOUGH_GRADIENT, 1.0, 40.0, 100.0, 28.0, 10, 120);

    // 5. ADIM: Tespit edilen çemberleri orijinal resim üzerine farklı renkle çiz
    Mat resultImg = colorImg.clone();

    cout << "=========================================================" << endl;
    cout << "CANNY + MEDIAN FILTRE + HOUGH CIRCLES SONUC RAPORU" << endl;
    cout << "=========================================================" << endl;
    cout << "Tespit Edilen Cember Sayisi: " << circles.size() << endl;

    for (size_t i = 0; i < circles.size(); ++i) {
        int centerX = cvRound(circles[i][0]);
        int centerY = cvRound(circles[i][1]);
        int radius  = cvRound(circles[i][2]);

        Point center(centerX, centerY);

        // Çember çevresini parlak YEŞİL (0, 255, 0) renkle çiz
        circle(resultImg, center, radius, Scalar(0, 255, 0), 2, LINE_AA);

        // Çember merkez noktasını KIRMIZI (0, 0, 255) renkle işaretle
        circle(resultImg, center, 3, Scalar(0, 0, 255), FILLED, LINE_AA);

        cout << "Cember " << (i + 1) << " -> Merkez: (" << centerX << ", " << centerY
             << ") | Yaricap: " << radius << " px" << endl;
    }

    imwrite("output_images/3_hough_circles_result.jpg", resultImg);
    cout << "=========================================================" << endl;
    cout << "Ciktilar output_images klasorune kaydedildi." << endl;

    return 0;
}