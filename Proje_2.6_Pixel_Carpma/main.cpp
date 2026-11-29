#include <iostream>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

int main() {
    string imgPath = "input_images/g_i_image2.jpg";
    Mat img = imread(imgPath, IMREAD_GRAYSCALE);

    if (img.empty()) {
        cout << "Goruntu okunamadi!" << endl;
        return -1;
    }

    Mat onlyMul, mulAndAdd;

    // 1. DURUM: Sadece 0.75 ile çarpma (alpha = 0.75, beta = 0)
    img.convertTo(onlyMul, -1, 0.75, 0);

    // 2. DURUM: 0.75 ile çarpıp 20 ekleme (alpha = 0.75, beta = 20)
    img.convertTo(mulAndAdd, -1, 0.75, 20);

    // Görsel karşılaştırma için dosyaları kaydet
    imwrite("output_images/gorev6_sadece_carpim.jpg", onlyMul);
    imwrite("output_images/gorev6_carpim_ve_toplam.jpg", mulAndAdd);

    // Sayısal karşılaştırma için resmin tam merkezindeki pikselin koordinatlarını al
    int r = img.rows / 2;
    int c = img.cols / 2;

    int originalPixel = img.at<uchar>(r, c);
    int onlyMulPixel = onlyMul.at<uchar>(r, c);
    int mulAndAddPixel = mulAndAdd.at<uchar>(r, c);

    cout << "--- SAYISAL KARSILASTIRMA (Merkez Piksel: Satir " << r << ", Sutun " << c << ") ---" << endl;
    cout << "Orijinal Deger         : " << originalPixel << endl;
    cout << "Sadece 0.75 ile Carpim : " << onlyMulPixel << endl;
    cout << "0.75 ile Carpim + 20   : " << mulAndAddPixel << endl;
    
    cout << "\nGorsel karsilastirma dosyasi output_images klasorune kaydedildi." << endl;

    return 0;
}