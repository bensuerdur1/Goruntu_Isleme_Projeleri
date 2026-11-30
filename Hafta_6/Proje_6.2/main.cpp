#include <iostream>
#include <vector>
#include <cmath>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

int main() {
    // 1. Resmi oku ve griye cevir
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

    // 2. Sin ve Cos degerlerini bastan hesaplayip bellekte (dizilerde) tutuyoruz
    // Her piksel icin tekrar tekrar sin() cos() hesaplamamak icin 0-179 derece arasi tablo yaptik
    double sinDegerleri[180];
    double cosDegerleri[180];
    const double PI = 3.14159265;

    for (int aci = 0; aci < 180; aci++) {
        double radyan = aci * PI / 180.0;
        sinDegerleri[aci] = sin(radyan);
        cosDegerleri[aci] = cos(radyan);
    }

    // 3. Oylama Matrisini (Accumulator) Olusturma
    // Goruntudeki en uzak mesafe kosegen uzunlugudur
    int maxRho = (int)sqrt(satir * satir + sutun * sutun);
    int rhoBoyutu = 2 * maxRho + 1; // Negatif rho degerlerini de diziye sigdirmak icin 2 kati aldik

    // Satirlar: rho mesafesi, Sutunlar: 0-179 arasi theta acisi
    vector<vector<int>> oyMatrisi(rhoBoyutu, vector<int>(180, 0));

    // 4. Oylama Islemi (Voting)
    // Kenar resmindeki her beyaz piksel icin olasi tum dogrulara oy veriyoruz
    for (int y = 0; y < satir; y++) {
        for (int x = 0; x < sutun; x++) {
            // Sadece kenar (beyaz) pikseller oylamaya katilir
            if (kenar.at<uchar>(y, x) > 0) {
                for (int theta = 0; theta < 180; theta++) {
                    // Hough formulu: rho = x * cos(theta) + y * sin(theta)
                    int rho = (int)round(x * cosDegerleri[theta] + y * sinDegerleri[theta]);

                    // Dizi indeksi negatif olamayacagi icin maxRho ekleyip kaydiriyoruz
                    int rhoIndex = rho + maxRho;

                    if (rhoIndex >= 0 && rhoIndex < rhoBoyutu) {
                        oyMatrisi[rhoIndex][theta]++; // Ilgili (rho, theta) hucresine 1 oy ekle
                    }
                }
            }
        }
    }

    // 5. Oylama Matrisini Resim Olarak Kaydetme
    // En yuksek oyu bulup 0-255 arasina oranliyoruz ki gozle gorebilelim
    int enYuksekOy = 0;
    for (int r = 0; r < rhoBoyutu; r++) {
        for (int t = 0; t < 180; t++) {
            if (oyMatrisi[r][t] > enYuksekOy) {
                enYuksekOy = oyMatrisi[r][t];
            }
        }
    }

    Mat oyResmi = Mat::zeros(rhoBoyutu, 180, CV_8UC1);
    if (enYuksekOy > 0) {
        for (int r = 0; r < rhoBoyutu; r++) {
            for (int t = 0; t < 180; t++) {
                oyResmi.at<uchar>(r, t) = (uchar)((oyMatrisi[r][t] * 255) / enYuksekOy);
            }
        }
    }
    imwrite("output_images/oylama_matrisi.jpg", oyResmi);
    cout << "Oylama matrisi kaydedildi. En yuksek oy: " << enYuksekOy << endl;

    // 6. Esik Degere Gore Dogrulari Bulma ve Orijinal Resim Uzerine Cizme
    Mat sonucResmi = resim.clone();
    int esikDegeri = 130; // En az 130 pikselin oy verdigi dogrulari kabul et
    int bulunanDogruSayisi = 0;

    for (int r = 0; r < rhoBoyutu; r++) {
        for (int theta = 0; theta < 180; theta++) {
            int oy = oyMatrisi[r][theta];

            if (oy >= esikDegeri) {
                // Ayni dogruyu 1 piksel kayik sekilde ust uste defalarca cizmesin diye
                // etrafindaki kucuk bolgede en buyuk oy mu diye bakiyoruz
                bool enBuyukMu = true;
                for (int dr = -3; dr <= 3; dr++) {
                    for (int dt = -3; dt <= 3; dt++) {
                        int nr = r + dr;
                        int nt = theta + dt;
                        if (nr >= 0 && nr < rhoBoyutu && nt >= 0 && nt < 180) {
                            if (oyMatrisi[nr][nt] > oy) {
                                enBuyukMu = false;
                            }
                        }
                    }
                }

                if (enBuyukMu) {
                    int gercekRho = r - maxRho; // Ekledigimiz maxRho'yu geri cikariyoruz
                    double a = cosDegerleri[theta];
                    double b = sinDegerleri[theta];

                    double x0 = a * gercekRho;
                    double y0 = b * gercekRho;

                    // Dogrunun iki uc noktasini hesapla
                    int x1 = (int)round(x0 + 1500 * (-b));
                    int y1 = (int)round(y0 + 1500 * (a));
                    int x2 = (int)round(x0 - 1500 * (-b));
                    int y2 = (int)round(y0 - 1500 * (a));

                    // Orijinal resim uzerine kirmizi cizgi ciz
                    line(sonucResmi, Point(x1, y1), Point(x2, y2), Scalar(0, 0, 255), 2);
                    bulunanDogruSayisi++;
                }
            }
        }
    }

    imwrite("output_images/hough_dogrular.jpg", sonucResmi);
    cout << "Esik degeri (" << esikDegeri << ") uzerinde bulunan dogru sayisi: " << bulunanDogruSayisi << endl;

    return 0;
}