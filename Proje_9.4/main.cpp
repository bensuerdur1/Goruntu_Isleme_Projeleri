#include <opencv2/opencv.hpp>
#include <iostream>

using namespace cv;
using namespace std;

int main() {
    // 1. Orijinal renkli görüntüyü aç (OpenCV varsayılan olarak BGR formatında okur)
    Mat orjinal = imread("input_images/renkli_ornek.bmp", IMREAD_COLOR);
    
    if (orjinal.empty()) {
        cout << "Hata: input_images klasorunde 'renkli_ornek.bmp' dosyasi bulunamadi!" << endl;
        return -1;
    }

    // 2. Dönüştürülecek yeni renk uzayları için boş matrisler oluştur
    Mat gri, hsv, yuv, lab;

    // 3. Renk uzayı dönüşümlerini yap
    // Not: OpenCV renkli resimleri RGB yerine BGR sıralamasıyla tuttuğu için 
    // dönüşüm kodları COLOR_BGR2... şeklindedir.
    cvtColor(orjinal, gri, COLOR_BGR2GRAY);
    cvtColor(orjinal, hsv, COLOR_BGR2HSV);
    cvtColor(orjinal, yuv, COLOR_BGR2YUV);
    cvtColor(orjinal, lab, COLOR_BGR2Lab);

    // 4. Dönüştürülen resimleri BMP formatında output_images klasörüne kaydet
    imwrite("output_images/uzay_1_gray.bmp", gri);
    imwrite("output_images/uzay_2_hsv.bmp", hsv);
    imwrite("output_images/uzay_3_yuv.bmp", yuv);
    imwrite("output_images/uzay_4_lab.bmp", lab);

    cout << "Islem basarili! 4 farkli renk uzayi output_images klasorune kaydedildi." << endl;

    return 0;
}