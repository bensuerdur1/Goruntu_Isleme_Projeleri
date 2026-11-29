#include <iostream>
#include <vector>
#include <cmath>
#include <cstdlib> // Rastgele sayı (rand) üretmek için
#include <ctime>   // Zaman fonksiyonları (srand için)
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

// 1. Görevden gelen Sinüs Üretme Fonksiyonu (Temel sinyalimiz)
void sinusUret(vector<double>& vec, double genlik, double frekans, double faz) {
    int boyut = vec.size();
    for (int i = 0; i < boyut; i++) {
        double x = (double)i / boyut; 
        vec[i] = genlik * sin(2 * M_PI * frekans * x + faz);
    }
}

// 2. GÖREV: Vektöre Rastgele Gürültü Ekleme Fonksiyonu
// Parametreler: Vektör referansı, genlik (amplitude) ve gürültü oranı (0.0 ile 1.0 arası)
void gurultuEkle(vector<double>& vec, double genlik, double gurultuOrani) {
    // Rastgele sayı üreticisini o anki saat ile başlat (her çalışmada farklı gürültü olsun diye)
    srand(time(0));
    
    for (int i = 0; i < vec.size(); i++) {
        // -1.0 ile 1.0 arasında rastgele bir ondalıklı sayı üret
        double rastgele = ((double)rand() / RAND_MAX) * 2.0 - 1.0;
        
        // Gürültü miktarını hesapla: (Genlik * Oran * Rastgele Yön/Büyüklük)
        double gurultuMiktari = genlik * gurultuOrani * rastgele;
        
        // Vektörün o anki elemanına (piksline) bu gürültüyü ekle
        vec[i] = vec[i] + gurultuMiktari;
    }
}

int main() {
    int boyut = 512;
    vector<double> sinyal(boyut, 0.0);
    double genlik = 100.0;
    
    // 1. Önce temiz sinüs dalgasını üret
    sinusUret(sinyal, genlik, 3.0, 0.0);
    
    // 2. Üzerine %20 (0.2) oranında gürültü ekle
    double oran = 0.2; 
    gurultuEkle(sinyal, genlik, oran);

    // --- GÖRSELLEŞTİRME ---
    int yukseklik = 300;
    Mat grafik(yukseklik, boyut, CV_8UC3, Scalar(255, 255, 255));
    int merkezY = yukseklik / 2;
    
    // Merkez çizgisi
    line(grafik, Point(0, merkezY), Point(boyut, merkezY), Scalar(200, 200, 200), 1);

    // Gürültülü dalgayı kırmızı renk (0, 0, 255) ile çizdiriyoruz
    for (int i = 1; i < boyut; i++) {
        Point onceki(i - 1, merkezY - (int)sinyal[i - 1]);
        Point suanki(i, merkezY - (int)sinyal[i]);
        line(grafik, onceki, suanki, Scalar(0, 0, 255), 2);
    }

    imwrite("output_images/hafta7_gurultulu_sinus.jpg", grafik);
    cout << "Sinyale %" << (oran * 100) << " oraninda gurultu eklendi ve kaydedildi!" << endl;

    return 0;
}