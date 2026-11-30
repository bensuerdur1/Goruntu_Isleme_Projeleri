#include <opencv2/opencv.hpp>
#include <iostream>

using namespace cv;
using namespace std;

int main() {
    // 1. 1000x1000 boyutundaki renkli resmi aç
    Mat renkliResim = imread("input_images/ornek_1000x1000.bmp", IMREAD_COLOR);
    
    if (renkliResim.empty()) {
        cout << "Resim bulunamadi veya okunamadi!" << endl;
        return -1;
    }

    // 2. Resmi ekranda göster
    //imshow("Renkli Orjinal Resim", renkliResim);
    //waitKey(0); // Pencereyi kapatmak için tuşa basılmasını bekle

    // 3. Gri tonlamalı resme (tek kanal) dönüştür
    Mat griResim;
    cvtColor(renkliResim, griResim, COLOR_BGR2GRAY);

    // 4. Yeni resmi BMP formatında diske kaydet
    imwrite("output_images/gri_1000x1000.bmp", griResim);
    
    return 0;
}