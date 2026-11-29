#include <opencv2/opencv.hpp>
#include <iostream>
#include <chrono> // Hassas süre ölçümü için

using namespace cv;
using namespace std;
using namespace std::chrono;

int main() {
    // --- 0. Ön Hazırlık: 8K Resim Oluşturma ---
    // 8K Çözünürlük: 7680 genişlik x 4320 yükseklik (3 Kanal BGR)
    // Beyaza yakın (200, 200, 200) düz bir resim oluşturup diske kaydediyoruz.
    Mat orjinal8K(4320, 7680, CV_8UC3, Scalar(200, 200, 200)); 
    imwrite("output_images/orjinal_8k.bmp", orjinal8K);
    cout << "8K test resmi olusturuldu (Yaklasik 95 MB)." << endl;

    // --- 1. Resmi OpenCV ile Açma ---
    Mat resim = imread("output_images/orjinal_8k.bmp", IMREAD_COLOR);
    if (resim.empty()) {
        cout << "Resim bulunamadi!" << endl;
        return -1;
    }

    // --- 2. SÜRE ÖLÇÜMÜ BAŞLANGICI ---
    // Sadece işleme süresini ölçmek için imread sonrasında sayacı başlatıyoruz
    auto basla = high_resolution_clock::now();

    // --- 3. Resmi Düzenleme (Her Pikseli 2'ye Bölme) ---
    // Hız için .at() yerine satır işaretçisi (.ptr) kullanıyoruz!
    for (int r = 0; r < resim.rows; r++) {
        // İlgili satırın bellekteki başlangıç adresini al
        uchar* satir = resim.ptr<uchar>(r);
        
        // Sütunları kanal sayısıyla çarparak tek boyutlu dizi gibi tarıyoruz
        for (int c = 0; c < resim.cols * resim.channels(); c++) {
            satir[c] /= 2; // Değeri 2'ye böl (örn: 200 ise 100 olacak)
        }
    }

    // (Not: Hoca eğer döngü istemeyip hazır operatör kabul etseydi 
    // sadece "resim = resim / 2;" yazmak yeterliydi, ancak döngü performansı göstermek mühendisliktir.)

    // --- 4. SÜRE ÖLÇÜMÜ BİTİŞİ ---
    auto bitis = high_resolution_clock::now();
    // Aradaki farkı milisaniye cinsine çevir
    auto gecenSure = duration_cast<milliseconds>(bitis - basla);

    cout << "Resmi isleme (2'ye bolme) suresi: " << gecenSure.count() << " milisaniye." << endl;

    // --- 5. Sonucu Kaydetme ---
    imwrite("output_images/islenmis_8k.bmp", resim);
    cout << "Islem tamamlandi. Yeni resim kaydedildi." << endl;

    return 0;
}