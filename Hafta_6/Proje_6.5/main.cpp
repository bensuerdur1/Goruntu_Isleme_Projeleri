#include <iostream>
#include <vector>
#include <cmath>
#include <cstdlib>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

int main() {
    // 1. Resmi oku ve Canny ile kenarlarini cikar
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
    double sinDegerleri[360];
    double cosDegerleri[360];
    const double PI = 3.14159265;

    for (int aci = 0; aci < 360; aci++) {
        double radyan = aci * PI / 180.0;
        sinDegerleri[aci] = sin(radyan);
        cosDegerleri[aci] = cos(radyan);
    }

    // 3. 3-Boyutlu Oylama Matrisini Olusturma
    int minYaricap = 15;
    int maxYaricap = 75;
    int yaricapSayisi = maxYaricap - minYaricap + 1;

    // 3 boyutlu matris: [merkezY][merkezX][yaricapIndeksi]
    vector<vector<vector<int>>> oyMatrisi(
        satir,
        vector<vector<int>>(sutun, vector<int>(yaricapSayisi, 0))
    );

    cout << "Es merkezli cemberler icin 3 boyutlu oylama basladi..." << endl;

    // 4. Oylama Islemi (Voting - Es Merkezli Cemberlere Ozel Oylama)
    // Post-processing yapmamak icin oy vermeden once ayni merkez ve ayni aci uzerinde
    // farkli yaricapta ikinci bir cember kenari var mi diye kontrol ediyoruz.
    int minYaricapFarki = 8; // Ayni cemberin kalin kenarini ikinci cember sanmamak icin minimum fark

    for (int y = 0; y < satir; y++) {
        for (int x = 0; x < sutun; x++) {
            // Sadece kenar (beyaz) pikseller oylamaya katilir
            if (kenar.at<uchar>(y, x) > 0) {
                for (int r1 = minYaricap; r1 <= maxYaricap; r1++) {
                    int r1Index = r1 - minYaricap;

                    for (int aci = 0; aci < 360; aci += 2) {
                        // 1. halka icin aday merkez koordinatlari
                        int merkezX = (int)round(x - r1 * cosDegerleri[aci]);
                        int merkezY = (int)round(y - r1 * sinDegerleri[aci]);

                        if (merkezY >= 0 && merkezY < satir && merkezX >= 0 && merkezX < sutun) {
                            // Ayni merkezde (merkezX, merkezY) ve ayni aci dogrultusunda
                            // farkli bir r2 yaricapinda ikinci bir halka kenari var mi bakiyoruz
                            bool esMerkezliMi = false;

                            for (int r2 = minYaricap; r2 <= maxYaricap; r2 += 2) {
                                if (abs(r2 - r1) < minYaricapFarki) {
                                    continue;
                                }

                                int digerX = (int)round(merkezX + r2 * cosDegerleri[aci]);
                                int digerY = (int)round(merkezY + r2 * sinDegerleri[aci]);

                                // Yuvarlama kaynakli 1 piksellik kaymalari kacirmamak icin yakin komsuluga bak
                                for (int dy = -1; dy <= 1; dy++) {
                                    for (int dx = -1; dx <= 1; dx++) {
                                        int kontrolY = digerY + dy;
                                        int kontrolX = digerX + dx;
                                        if (kontrolY >= 0 && kontrolY < satir && kontrolX >= 0 && kontrolX < sutun) {
                                            if (kenar.at<uchar>(kontrolY, kontrolX) > 0) {
                                                esMerkezliMi = true;
                                                break;
                                            }
                                        }
                                    }
                                    if (esMerkezliMi) break;
                                }
                                if (esMerkezliMi) break;
                            }

                            // Sadece es merkezli ikinci bir kenar varsa 3B oylama matrisine oy ekle
                            if (esMerkezliMi) {
                                oyMatrisi[merkezY][merkezX][r1Index]++;
                            }
                        }
                    }
                }
            }
        }
    }

    // Kontrol amacli matristeki en yuksek oyu bulalim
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

    // 5. Esik Degere Gore Bulunan Cemberleri Orijinal Resim Uzerine Cizme
    // Oylama asamasinda sadece es merkezli cemberlere oy verildigi icin
    // burada dogrudan esik degerini gecenleri ciziyoruz.
    Mat sonucResmi = resim.clone();
    int esikDegeri = 75;
    int bulunanCemberSayisi = 0;

    for (int y = 0; y < satir; y++) {
        for (int x = 0; x < sutun; x++) {
            for (int rIdx = 0; rIdx < yaricapSayisi; rIdx++) {
                int oy = oyMatrisi[y][x][rIdx];

                if (oy >= esikDegeri) {
                    // Ayni halkayi 1-2 piksel kayik sekilde ust uste cizmemek icin yerel maksimum kontrolu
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

                        circle(sonucResmi, Point(x, y), gercekYaricap, Scalar(0, 255, 0), 2);
                        circle(sonucResmi, Point(x, y), 3, Scalar(0, 0, 255), -1);

                        bulunanCemberSayisi++;
                        cout << "Es Merkezli Cember " << bulunanCemberSayisi
                             << " -> Merkez: (" << x << ", " << y << ")"
                             << " | Yaricap: " << gercekYaricap
                             << " | Oy: " << oy << endl;
                    }
                }
            }
        }
    }

    imwrite("output_images/es_merkezli_cemberler.jpg", sonucResmi);
    cout << "Esik degeri (" << esikDegeri << ") uzerinde bulunan toplam cember: " << bulunanCemberSayisi << endl;

    return 0;
}