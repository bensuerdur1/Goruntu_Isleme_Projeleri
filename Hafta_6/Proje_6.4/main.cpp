#include <iostream>
#include <vector>
#include <cmath>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

int main() {
    // 1. Resmi oku ve kenarlarini bul
    Mat resim = imread("input_images/images5.jpg");
    if (resim.empty()) {
        cout << "Resim acilamadi!" << endl;
        return -1;
    }

    Mat gri, kenar;
    cvtColor(resim, gri, COLOR_BGR2GRAY);
    GaussianBlur(gri, gri, Size(3, 3), 1.0);
    Canny(gri, kenar, 50, 150);

    int satir = kenar.rows;
    int sutun = kenar.cols;

    // 2. Sin ve Cos degerlerini bastan hesaplayip bellekte tutuyoruz
    // Cember 360 derece oldugu icin 0-359 arasi tum acilari diziye kaydettik
    double sinDegerleri[360];
    double cosDegerleri[360];
    const double PI = 3.14159265;

    for (int aci = 0; aci < 360; aci++) {
        double radyan = aci * PI / 180.0;
        sinDegerleri[aci] = sin(radyan);
        cosDegerleri[aci] = cos(radyan);
    }

    // 3. 3-Boyutlu Oylama Matrisini (Accumulator) Olusturma
    // Aranacak minimum ve maksimum yaricap araligini belirliyoruz
    int minYaricap = 15;
    int maxYaricap = 75;
    int yaricapSayisi = maxYaricap - minYaricap + 1;

    // 3 boyutlu matris: [merkezY][merkezX][yaricapIndeksi]
    vector<vector<vector<int>>> oyMatrisi(
        satir,
        vector<vector<int>>(sutun, vector<int>(yaricapSayisi, 0))
    );

    cout << "3 boyutlu oylama islemi basladi, lutfen bekleyin..." << endl;

    // 4. Oylama Islemi (Voting)
    // Kenar resmindeki her beyaz piksel icin olasi cember merkezlerine oy veriyoruz
    for (int y = 0; y < satir; y++) {
        for (int x = 0; x < sutun; x++) {
            // Sadece kenar (beyaz) pikseller oylamaya katilir
            if (kenar.at<uchar>(y, x) > 0) {
                for (int r = minYaricap; r <= maxYaricap; r++) {
                    int rIndex = r - minYaricap;

                    for (int aci = 0; aci < 360; aci++) {
                        // Cember merkez formulu: a = x - r*cos(theta), b = y - r*sin(theta)
                        int merkezX = (int)round(x - r * cosDegerleri[aci]);
                        int merkezY = (int)round(y - r * sinDegerleri[aci]);

                        // Hesaplanan merkez resim sinirlari icindeyse oy ver
                        if (merkezY >= 0 && merkezY < satir && merkezX >= 0 && merkezX < sutun) {
                            oyMatrisi[merkezY][merkezX][rIndex]++;
                        }
                    }
                }
            }
        }
    }

    // Kontrol amacli oylama matrisindeki en yuksek oyu bulalim
    int enYuksekOy = 0;
    for (int y = 0; y < satir; y++) {
        for (int x = 0; x < sutun; x++) {
            for (int rIdx = 0; rIdx < yaricapSayisi; rIdx++) {
                if (oyMatrisi[y][x][rIdx] > enYuksekOy) {
                    enYuksekOy = oyMatrisi[y][x][rIdx];
                }
            }
        }
    }
    cout << "Oylama bitti. Matristeki en yuksek oy: " << enYuksekOy << endl;

    // 5. Esik Degere Gore Cemberleri Bulma ve Orijinal Resim Uzerine Cizme
    Mat sonucResmi = resim.clone();
    int esikDegeri = 145; // Bu degeri enYuksekOy'a gore artirip azaltabilirsin
    int bulunanCemberSayisi = 0;

    for (int y = 0; y < satir; y++) {
        for (int x = 0; x < sutun; x++) {
            for (int rIdx = 0; rIdx < yaricapSayisi; rIdx++) {
                int oy = oyMatrisi[y][x][rIdx];

                if (oy >= esikDegeri) {
                    // Ayni cemberi 1-2 piksel kayik sekilde ust uste defalarca cizmesin diye
                    // 3 boyutlu komsulukta en buyuk oy bu hucrede mi diye kontrol ediyoruz
                    bool enBuyukMu = true;
                    for (int dy = -5; dy <= 5; dy++) {
                        for (int dx = -5; dx <= 5; dx++) {
                            for (int dr = -3; dr <= 3; dr++) {
                                int ny = y + dy;
                                int nx = x + dx;
                                int nr = rIdx + dr;

                                if (ny >= 0 && ny < satir && nx >= 0 && nx < sutun && nr >= 0 && nr < yaricapSayisi) {
                                    if (oyMatrisi[ny][nx][nr] > oy) {
                                        enBuyukMu = false;
                                    }
                                }
                            }
                        }
                    }

                    if (enBuyukMu) {
                        int gercekYaricap = rIdx + minYaricap;

                        // Bulunan cemberi yesil renkle, merkez noktasini kirmizi renkle ciz
                        circle(sonucResmi, Point(x, y), gercekYaricap, Scalar(0, 255, 0), 2);
                        circle(sonucResmi, Point(x, y), 3, Scalar(0, 0, 255), -1);

                        bulunanCemberSayisi++;
                        cout << "Cember " << bulunanCemberSayisi
                             << " -> Merkez: (" << x << ", " << y << ")"
                             << " | Yaricap: " << gercekYaricap
                             << " | Oy: " << oy << endl;
                    }
                }
            }
        }
    }

    imwrite("output_images/hough_cemberler.jpg", sonucResmi);
    cout << "Esik degeri (" << esikDegeri << ") uzerinde bulunan toplam cember: " << bulunanCemberSayisi << endl;

    return 0;
}