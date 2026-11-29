#include <opencv2/opencv.hpp>
#include <iostream>
#include <algorithm> // max ve min fonksiyonları için

using namespace cv;
using namespace std;

int main() {
    // 1. Orijinal görüntüyü aç 
    Mat orjinal = imread("input_images/insan.jpg", IMREAD_COLOR);
    
    if (orjinal.empty()) {
        cout << "Resim bulunamadi! 'insan.jpg' dosyasini kontrol edin." << endl;
        return -1;
    }

    // 2. Üzerinde değişiklik yapacağımız kopyaları ve HSV uzayını oluştur
    Mat rgb_sonuc = orjinal.clone();
    Mat hsv_sonuc = orjinal.clone();
    
    Mat hsv_uzayi;
    cvtColor(orjinal, hsv_uzayi, COLOR_BGR2HSV); // İşlem kolaylığı için HSV'ye çevir

    // 3. Pikselleri tarayarak ten rengi tespiti yap
    for (int r = 0; r < orjinal.rows; r++) {
        // Hızlı bellek erişimi için satır işaretçileri (pointer)
        uchar* p_rgb = rgb_sonuc.ptr<uchar>(r);
        uchar* p_hsv_oku = hsv_uzayi.ptr<uchar>(r);
        uchar* p_hsv_yaz = hsv_sonuc.ptr<uchar>(r);

        for (int c = 0; c < orjinal.cols; c++) {
            // --- BÖLÜM 1: RGB UZAYINDA TEN TESPİTİ ---
            // OpenCV renkleri BGR sırasında okur
            int B = p_rgb[c * 3];
            int G = p_rgb[c * 3 + 1];
            int R = p_rgb[c * 3 + 2];

            // Ten renginin RGB'deki standart literatür formülü
            int max_val = max({R, G, B});
            int min_val = min({R, G, B});
            bool tenMiRGB = (R > 95 && G > 40 && B > 20 && 
                            (max_val - min_val > 15) && 
                            abs(R - G) > 15 && R > G && R > B);

            // Eğer ten değilse, pikseli tam kırmızı yap (BGR formatında: 0, 0, 255)
            if (!tenMiRGB) {
                p_rgb[c * 3]     = 0;   // Mavi kanalı sıfırla
                p_rgb[c * 3 + 1] = 0;   // Yeşil kanalı sıfırla
                p_rgb[c * 3 + 2] = 255; // Kırmızı kanalını fulle
            }

            // --- BÖLÜM 2: DAHA UYGUN UZAY OLAN 'HSV' İLE TEN TESPİTİ ---
            // H (Renk), S (Doygunluk), V (Parlaklık)
            int H = p_hsv_oku[c * 3];
            int S = p_hsv_oku[c * 3 + 1];
            int V = p_hsv_oku[c * 3 + 2];

            // HSV'de ten rengi formülü
            bool tenMiHSV = (H >= 0 && H <= 20) && (S >= 40 && S <= 255) && (V >= 80 && V <= 255);

            // Eğer ten değilse, HSV sonuç matrisindeki o pikseli kırmızı yap
            if (!tenMiHSV) {
                p_hsv_yaz[c * 3]     = 0;
                p_hsv_yaz[c * 3 + 1] = 0;
                p_hsv_yaz[c * 3 + 2] = 255;
            }
        }
    }

    // 4. Sonuçları JPG olarak diske kaydet
    // OpenCV uzantıyı görüp otomatik olarak JPEG sıkıştırması uygulayacaktır.
    imwrite("output_images/gorev5_rgb_sonuc.jpg", rgb_sonuc);
    imwrite("output_images/gorev5_hsv_sonuc.jpg", hsv_sonuc);

    cout << "Ten tespiti tamamlandi! RGB ve HSV sonuclari JPG olarak kaydedildi." << endl;

    return 0;
}