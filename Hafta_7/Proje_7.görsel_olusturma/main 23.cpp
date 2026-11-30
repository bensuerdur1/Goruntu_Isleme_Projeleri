#include <iostream>
#include <cmath>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

int main() {
    // Görsel boyutu (512x512)
    int boyut = 512;
    Mat zonePlate(boyut, boyut, CV_8UC1);

    // Merkez koordinatları
    int cx = boyut / 2;
    int cy = boyut / 2;
    
    // k sabiti dalgaların merkezden dışa doğru ne kadar hızlı sıklaşacağını belirler
    // Görseldeki sıklığı yakalamak için 0.002 ideal bir değerdir
    double k = 0.002; 

    for (int y = 0; y < boyut; y++) {
        for (int x = 0; x < boyut; x++) {
            // Merkezden uzaklığın karesi (r^2)
            double r_kare = (x - cx) * (x - cx) + (y - cy) * (y - cy);
            double r = sqrt(r_kare);
            
            // Görseldeki gibi dairesel alanın dışını (köşeleri) siyah (0) yapıyoruz
            if (r > boyut / 2) {
                zonePlate.at<uchar>(y, x) = 0;
            } else {
                // Zone Plate matematiksel formülü: cos(k * r^2)
                // Sonuç -1 ile 1 arasında çıkar. Bunu 0-255 piksel aralığına normalize ediyoruz.
                double dalgaDegeri = cos(k * r_kare);
                zonePlate.at<uchar>(y, x) = saturate_cast<uchar>(127.5 * (dalgaDegeri + 1.0));
            }
        }
    }

    // Görüntüyü kaydet
    imwrite("output_images/orijinal_zone_plate.jpg", zonePlate);
    cout << "Zone Plate (Bolge Plakasi) test goruntusu basariyla olusturuldu!" << endl;

    return 0;
}