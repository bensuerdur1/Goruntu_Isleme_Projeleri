#include <iostream>
#include <vector>
#include <string>
#include <filesystem>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;
namespace fs = std::filesystem;

// =========================================================================
// 1. MANUEL GRİ TONLAMA FONKSİYONU (ITU-R BT.601 Luminance)
// =========================================================================
Mat customBGR2Gray(const Mat& bgrImg) {
    Mat grayImg(bgrImg.rows, bgrImg.cols, CV_8UC1);

    for (int r = 0; r < bgrImg.rows; ++r) {
        for (int c = 0; c < bgrImg.cols; ++c) {
            Vec3b pixel = bgrImg.at<Vec3b>(r, c);
            double b = static_cast<double>(pixel[0]);
            double g = static_cast<double>(pixel[1]);
            double red = static_cast<double>(pixel[2]);

            double luminance = 0.299 * red + 0.587 * g + 0.114 * b;
            grayImg.at<uchar>(r, c) = static_cast<uchar>(round(max(0.0, min(255.0, luminance))));
        }
    }
    return grayImg;
}

// =========================================================================
// 2. GÜVENLİK X-RAY RENK PALETİ (256 SEVİYELİ LOOK-UP TABLE) VE RENKLENDİRME
// =========================================================================
vector<Vec3b> createSecurityXRayPalette() {
    vector<Vec3b> lut(256);

    // Kontrol noktaları: {Parlaklık Seviyesi, BGR Renk Değeri}
    struct ColorStop {
        int intensity;
        Vec3b bgr;
    };

    vector<ColorStop> stops = {
        {0,   Vec3b(0,   0,   230)}, // 0   : Çok yoğun metal / tehdit -> Parlak Kırmızı (Yüksek uyarı)
        {55,  Vec3b(210, 60,  0)},   // 55  : Yoğun metal alaşımları   -> Koyu Mavi
        {115, Vec3b(140, 200, 20)},  // 115 : Orta yoğunluk / inorganik -> Yeşil-Turkuaz
        {175, Vec3b(0,   175, 255)}, // 175 : Düşük yoğunluk / organik  -> Turuncu-Sarı
        {225, Vec3b(170, 225, 255)}, // 225 : İnce katmanlar            -> Açık Şeftali
        {255, Vec3b(255, 255, 255)}  // 255 : Boş arka plan (hava)      -> Beyaz
    };

    // Kontrol noktaları arasında doğrusal renk geçişi (Linear Interpolation) uygula
    for (size_t s = 0; s < stops.size() - 1; ++s) {
        int startIdx = stops[s].intensity;
        int endIdx   = stops[s + 1].intensity;
        Vec3b c1     = stops[s].bgr;
        Vec3b c2     = stops[s + 1].bgr;

        for (int i = startIdx; i <= endIdx; ++i) {
            double t = static_cast<double>(i - startIdx) / (endIdx - startIdx);
            uchar b = static_cast<uchar>(round(c1[0] + t * (c2[0] - c1[0])));
            uchar g = static_cast<uchar>(round(c1[1] + t * (c2[1] - c1[1])));
            uchar r = static_cast<uchar>(round(c1[2] + t * (c2[2] - c1[2])));
            lut[i] = Vec3b(b, g, r);
        }
    }

    return lut;
}

Mat applySecurityColorMap(const Mat& grayImg, const vector<Vec3b>& lut) {
    Mat coloredImg(grayImg.rows, grayImg.cols, CV_8UC3);

    for (int r = 0; r < grayImg.rows; ++r) {
        for (int c = 0; c < grayImg.cols; ++c) {
            uchar intensity = grayImg.at<uchar>(r, c);
            coloredImg.at<Vec3b>(r, c) = lut[intensity];
        }
    }
    return coloredImg;
}
// -------------------------------------------------------------------------
// YORUM 1 (Neden Bu Renk Paleti Seçildi?):
// 1. İnsan gözü gri tonlamalı bir görüntüde yalnızca 30-40 farklı parlaklık
//    seviyesini ayırt edebilirken, renk özü (Hue) ve doygunluk farklarında
//    binlerce tonu kolaylıkla seçebilir. Bu nedenle tek kanallı gri tonlama
//    yerine çok renkli (Pseudo-Color / False-Color) bir palet tercih edilmiştir.
// 2. X-Ray bagaj tarama sistemlerinde X-ışınlarının engelsiz geçtiği boş arka
//    plan yüksek parlaklık değerine (255), yoğun metaller (bıçak, silah vb.
//    tehdit unsurları) ise X-ışınını soğurduğu için düşük parlaklık değerine
//    (0-60) sahiptir.
// 3. Seçilen palet; boş arka planı beyaz (255) bırakarak operatörün göz
//    yorgunluğunu önler, organik/düşük yoğunluklu bölgeleri turuncu-yeşil
//    tonlarına ayırır ve en kritik tehdit bölgesi olan düşük parlaklıktaki
//    yoğun metalleri yüksek kontrastlı koyu mavi ve parlak kırmızıya boyayarak
//    operatörün gizli nesneleri saniyeler içinde fark etmesini sağlar.
// -------------------------------------------------------------------------

// Yan yana kıyaslama için tek kanallı gri görüntüyü 3 kanala kopyalayan yardımcı fonksiyon
Mat grayTo3Channel(const Mat& grayImg) {
    Mat out(grayImg.rows, grayImg.cols, CV_8UC3);
    for (int r = 0; r < grayImg.rows; ++r) {
        for (int c = 0; c < grayImg.cols; ++c) {
            uchar v = grayImg.at<uchar>(r, c);
            out.at<Vec3b>(r, c) = Vec3b(v, v, v);
        }
    }
    return out;
}

// Orijinal RGB ile üretilen renkli görüntü arasındaki ortalama kanal farkını (MAE) ölçer
double computeMeanChannelDiff(const Mat& orig, const Mat& generated) {
    long long totalDiff = 0;
    long long totalElements = static_cast<long long>(orig.rows) * orig.cols * 3;

    for (int r = 0; r < orig.rows; ++r) {
        for (int c = 0; c < orig.cols; ++c) {
            Vec3b p1 = orig.at<Vec3b>(r, c);
            Vec3b p2 = generated.at<Vec3b>(r, c);
            for (int ch = 0; ch < 3; ++ch) {
                totalDiff += abs(static_cast<int>(p1[ch]) - static_cast<int>(p2[ch]));
            }
        }
    }
    return static_cast<double>(totalDiff) / totalElements;
}

int main() {
    string inputDir  = "input_images";
    string outputDir = "output_images";

    // input_images klasöründeki görüntü dosyalarını bul ve alfabetik sırala
    vector<fs::path> imagePaths;
    for (const auto& entry : fs::directory_iterator(inputDir)) {
        if (entry.is_regular_file()) {
            string ext = entry.path().extension().string();
            transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
            if (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp") {
                imagePaths.push_back(entry.path());
            }
        }
    }
    sort(imagePaths.begin(), imagePaths.end());

    if (imagePaths.empty()) {
        cout << "Hata: input_images klasorunde goruntu bulunamadi!" << endl;
        return -1;
    }

    vector<Vec3b> securityLUT = createSecurityXRayPalette();
    int limit = min(5, static_cast<int>(imagePaths.size()));

    cout << "=========================================================================" << endl;
    cout << "X-RAY GRI TONLAMA VE GUVENLIK OPERATORU RENKLENDIRME RAPORU (" << limit << " Goruntu)" << endl;
    cout << "=========================================================================" << endl;

    for (int i = 0; i < limit; ++i) {
        string filePath = imagePaths[i].string();
        string fileName = imagePaths[i].filename().string();

        Mat origBGR = imread(filePath, IMREAD_COLOR);
        if (origBGR.empty()) continue;

        // Adım 1: Orijinal renkli görüntüyü gri tonlamalı görüntüye dönüştür
        Mat grayImg = customBGR2Gray(origBGR);

        // Adım 2: Gri tonlamalı görüntüyü güvenlik paletiyle renklendir
        Mat pseudoColored = applySecurityColorMap(grayImg, securityLUT);
        // ---------------------------------------------------------------------
        // YORUM 2 (Üretilen Resim ile Orijinal Renkli Resim Arasındaki Farklar):
        // 1. Bilgi Kaybı (3 Kanallı Fiziksel Veri -> 1 Kanallı Parlaklık):
        //    Orijinal ThreadsRGB görüntüleri çift enerjili (Dual-Energy) X-Ray
        //    tarayıcılardan elde edildiği için renkler maddenin atom numarasını
        //    (organik, inorganik, metal ayrımını) doğrudan temsil eder. Görüntüyü
        //    önce gri tonlamaya çevirdiğimizde 3 kanallı madde kimliği bilgisi tek
        //    bir parlaklık değerine (Luminance) indirgenir ve kaybolur.
        // 2. Tek Değişkenli Eşleme (Pseudo-Coloring Sınırı):
        //    Gri tonlamadan sonra uygulanan renklendirme (LUT), yalnızca piksel
        //    parlaklık yoğunluğunu renge dönüştürür; kaybolan atom numarası
        //    bilgisini geri getiremez. Bu nedenle orijinal resimde farklı renkte
        //    olan ancak aynı parlaklığa sahip iki farklı madde (örneğin kalın bir
        //    plastik ile ince bir metal), ürettiğimiz resimde aynı renge boyanır.
        // 3. Görsel ve Operasyonel Fark:
        //    Orijinal görüntü madde türüne göre renklendirme sunarken; ürettiğimiz
        //    görüntü yoğunluk/parlaklık basamaklarını keskin renk geçişleriyle
        //    ayırarak özellikle koyu bölgelerdeki tehdit silüetlerinin sınırlarını
        //    ve katman geçişlerini daha belirgin hale getirir.
        // ---------------------------------------------------------------------

        double meanDiff = computeMeanChannelDiff(origBGR, pseudoColored);

        // Çıktıları ve yan yana 3'lü kıyaslama görselini kaydet
        imwrite(outputDir + "/1_gray_" + fileName, grayImg);
        imwrite(outputDir + "/2_colored_" + fileName, pseudoColored);

        Mat comparison;
        hconcat(vector<Mat>{origBGR, grayTo3Channel(grayImg), pseudoColored}, comparison);
        imwrite(outputDir + "/3_compare_" + fileName, comparison);

        cout << "[" << (i + 1) << "/" << limit << "] " << left << setw(25) << fileName
             << " | Boyut: " << origBGR.cols << "x" << origBGR.rows
             << " | Orijinal vs Uretilen Ort. Fark: " << fixed << setprecision(2) << meanDiff << endl;
    }

    cout << "=========================================================================" << endl;
    cout << "Tum gri, renklendirilmis ve yan yana karsilastirma gorselleri kaydedildi." << endl;

    return 0;
}