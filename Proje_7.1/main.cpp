#include <iostream>
#include <vector>
#include <cmath> // Matematiksel işlemler (sin, M_PI) için gereklidir
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

// 1. Sinüs Dalgası Üreten Fonksiyon
// Parametreler: Vektör referansı (&), genlik (amplitude), frekans (frequency), faz (phase)
void sinusUret(vector<double>& vec, double genlik, double frekans, double faz) {
    int boyut = vec.size();
    
    for (int i = 0; i < boyut; i++) {
        // i / boyut: x ekseninde 0.0 ile 1.0 arasında oransal bir ilerleme sağlar.
        double x = (double)i / boyut; 
        
        // sin() fonksiyonu radyan cinsinden çalışır (2 * Pi * frekans * x + faz)
        vec[i] = genlik * sin(2 * M_PI * frekans * x + faz);
    }
}

int main() {
    // Vektör boyutu 2'nin kuvveti olarak belirlendi (2^9 = 512)
    int boyut = 512;
    // 512 elemanlı, içi 0.0 ile dolu bir vektör oluştur
    vector<double> dalgaVektoru(boyut, 0.0);

    // Parametrelerin belirlenmesi
    double genlik = 100.0; // Dalgasının yüksekliği (piksel cinsinden)
    double frekans = 3.0;  // Ekranda kaç tane tam dalga döngüsü göreceğimiz
    double faz = 0.0;      // Başlangıç noktasındaki kayma miktarı

    // Fonksiyonu çağırarak vektörün içini sinüs değerleriyle dolduruyoruz
    sinusUret(dalgaVektoru, genlik, frekans, faz);

    // --- GÖRSELLEŞTİRME (OpenCV) ---
    int yukseklik = 300;
    // 512 genişliğinde, 300 yüksekliğinde beyaz (255,255,255) boş bir görüntü matrisi
    Mat grafik(yukseklik, boyut, CV_8UC3, Scalar(255, 255, 255));

    // Tam ortaya referans olması için yatay bir x ekseni çizgisi çiz
    int merkezY = yukseklik / 2;
    line(grafik, Point(0, merkezY), Point(boyut, merkezY), Scalar(200, 200, 200), 1);

    // Vektörün içindeki değerleri okuyup noktaları ardışık çizgilerle (line) birleştir
    for (int i = 1; i < boyut; i++) {
        // OpenCV'de Y ekseni yukarıdan aşağıya doğru arttığı için değeri merkezden çıkarıyoruz
        Point oncekiNokta(i - 1, merkezY - (int)dalgaVektoru[i - 1]);
        Point suankiNokta(i, merkezY - (int)dalgaVektoru[i]);
        
        // İki noktayı mavi renkli (255, 0, 0) bir çizgiyle birleştir
        line(grafik, oncekiNokta, suankiNokta, Scalar(255, 0, 0), 2);
    }

    // Çizilen grafiği output_images klasörüne kaydet
    imwrite("output_images/hafta7_sinus_dalgasi.jpg", grafik);
    cout << "Sinus dalgasi vektore dolduruldu ve gorsellestirildi!" << endl;

    return 0;
} 