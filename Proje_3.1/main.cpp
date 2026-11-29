#include <iostream>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

int main() {
    // 1. Görüntüyü gri tonlamalı (tek kanallı) olarak oku
    string imgPath = "input_images/g_i_image2.jpg";
    Mat img = imread(imgPath, IMREAD_GRAYSCALE);

    if (img.empty()) {
        cout << "Goruntu bulunamadi!" << endl;
        return -1;
    }

    // 2. Minimum ve Maksimum piksel değerlerini manuel bulma
    int minVal = 255;
    int maxVal = 0;

    for (int r = 0; r < img.rows; r++) {
        for (int c = 0; c < img.cols; c++) {
            int pixel = img.at<uchar>(r, c);
            if (pixel < minVal) minVal = pixel;
            if (pixel > maxVal) maxVal = pixel;
        }
    }

    cout << "--- MANUEL KONTRAST OLCEKLEME ---" << endl;
    cout << "Orijinal Minimum Deger : " << minVal << endl;
    cout << "Orijinal Maksimum Deger: " << maxVal << endl;

    // 3. Doğrusal Ölçekleme (Contrast Stretching) Uygulama
    Mat olceklendi = Mat::zeros(img.size(), img.type());

    for (int r = 0; r < img.rows; r++) {
        for (int c = 0; c < img.cols; c++) {
            int pixel = img.at<uchar>(r, c);
            
            // Matematiksel Formül: Yeni = (Eski - Min) * 255 / (Max - Min)
            double yeniPiksel = (double)(pixel - minVal) * 255.0 / (maxVal - minVal);
            
            // Degerlerin 0-255 arasinda kalmasini garantilemek icin saturate_cast
            olceklendi.at<uchar>(r, c) = saturate_cast<uchar>(yeniPiksel);
        }
    }

    // Yeni değerlerin kontrolü
    int yeniMin = 255, yeniMax = 0;
    for (int r = 0; r < olceklendi.rows; r++) {
        for (int c = 0; c < olceklendi.cols; c++) {
            int pixel = olceklendi.at<uchar>(r, c);
            if (pixel < yeniMin) yeniMin = pixel;
            if (pixel > yeniMax) yeniMax = pixel;
        }
    }
    
    cout << "Olceklenmis Minimum Deger : " << yeniMin << endl;
    cout << "Olceklenmis Maksimum Deger: " << yeniMax << endl;

    // 4. Karşılaştırma için yan yana birleştirip kaydet
    Mat karsilastirma;
    hconcat(img, olceklendi, karsilastirma); 
    imwrite("output_images/hafta3_dogrusal_olcekleme.jpg", karsilastirma);

    cout << "Islem tamamlandi. Gorsel kaydedildi." << endl;

    return 0;
}