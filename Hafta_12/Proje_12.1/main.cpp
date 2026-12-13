#include <iostream>
#include <vector>
#include <string>
#include <iomanip>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

struct MatchMethodInfo {
    string name;          // Yöntem adı
    int mode;             // OpenCV TemplateMatchModes sabiti
    bool useMinLoc;       // SQDIFF yöntemlerinde en iyi eşleşme minimum noktadadır
    Scalar boxColor;      // Tespit dikdörtgeni rengi (BGR)
};

int main() {
    // 1. Ana fikstür görüntüsünü ve aranacak şablon parçasını oku
    Mat img   = imread("input_images/fikstur_A.png", IMREAD_COLOR);
    Mat templ = imread("input_images/sablon_parca.png", IMREAD_COLOR);

    if (img.empty() || templ.empty()) {
        cout << "Hata: input_images klasorundeki fikstur_A.png veya sablon_parca.png okunamadi!" << endl;
        return -1;
    }

    if (templ.cols > img.cols || templ.rows > img.rows) {
        cout << "Hata: Sablon goruntusu ana goruntuden buyuk olamaz!" << endl;
        return -1;
    }

    // 2. OpenCV matchTemplate'in desteklediği 6 farklı yöntem
    vector<MatchMethodInfo> methods = {
        {"TM_SQDIFF",        TM_SQDIFF,        true,  Scalar(0, 0, 255)},     // Kırmızı
        {"TM_SQDIFF_NORMED", TM_SQDIFF_NORMED, true,  Scalar(0, 140, 255)},   // Turuncu
        {"TM_CCORR",         TM_CCORR,         false, Scalar(255, 0, 255)},   // Mor
        {"TM_CCORR_NORMED",  TM_CCORR_NORMED,  false, Scalar(255, 200, 0)},   // Açık Mavi
        {"TM_CCOEFF",        TM_CCOEFF,        false, Scalar(0, 220, 220)},   // Sarı
        {"TM_CCOEFF_NORMED", TM_CCOEFF_NORMED, false, Scalar(0, 255, 0)}      // Yeşil
    };

    vector<Mat> detectionPanels; // Tespit edilen konumları gösteren paneller
    vector<Mat> scorePanels;     // Normalize edilmiş 6 skor haritası

    cout << "======================================================================================" << endl;
    cout << "FIKSTURDE TEK PARCA BULMA - 6 FARKLI MATCHTEMPLATE YONTEMI ANALIZI" << endl;
    cout << "Ana Goruntu: " << img.cols << "x" << img.rows
         << " | Sablon: " << templ.cols << "x" << templ.rows << endl;
    cout << "======================================================================================" << endl;
    cout << left << setw(20) << "Yontem"
         << " | " << setw(16) << "En Iyi Konum"
         << " | " << setw(14) << "Kriter"
         << " | " << "Ham Skor Degeri" << endl;
    cout << "--------------------------------------------------------------------------------------" << endl;

    // 3. Her bir yöntemi çalıştır, minMaxLoc ile konumu bul ve görselleştir
    for (size_t i = 0; i < methods.size(); ++i) {
        const auto& m = methods[i];

        // 3A. Şablon eşleştirme skor matrisini hesapla (CV_32FC1)
        Mat result;
        matchTemplate(img, templ, result, m.mode);

        // 3B. cv::minMaxLoc ile en küçük ve en büyük skor konumlarını bul
        double minVal = 0.0, maxVal = 0.0;
        Point minLoc, maxLoc;
        minMaxLoc(result, &minVal, &maxVal, &minLoc, &maxLoc);

        Point bestLoc   = m.useMinLoc ? minLoc : maxLoc;
        double bestVal  = m.useMinLoc ? minVal : maxVal;
        string critText = m.useMinLoc ? "Minimum (minLoc)" : "Maksimum (maxLoc)";

        cout << left << setw(20) << m.name
             << " | (" << setw(4) << bestLoc.x << ", " << setw(4) << bestLoc.y << ")"
             << "   | " << setw(16) << critText
             << " | " << fixed << setprecision(4) << bestVal << endl;

        // 3C. Ana görüntü üzerinde tespit edilen parçayı çerçeve içine al
        Mat detImg = img.clone();
        Point bottomRight(bestLoc.x + templ.cols, bestLoc.y + templ.rows);
        rectangle(detImg, bestLoc, bottomRight, m.boxColor, 3);
        putText(detImg, m.name + " (" + to_string(bestLoc.x) + "," + to_string(bestLoc.y) + ")",
                Point(12, 30), FONT_HERSHEY_SIMPLEX, 0.75, m.boxColor, 2, LINE_AA);

        imwrite("output_images/tespit_" + to_string(i + 1) + "_" + m.name + ".jpg", detImg);
        detectionPanels.push_back(detImg);

        // 3D. Skor haritasını [0, 255] aralığına normalize et ve renklendir
        Mat normScore8U, colorScoreMap;
        normalize(result, normScore8U, 0, 255, NORM_MINMAX, CV_8U);
        applyColorMap(normScore8U, colorScoreMap, COLORMAP_JET);

        // Skor haritası üzerinde seçilen en iyi tepe/çukur noktasını beyaz halka ile işaretle
        circle(colorScoreMap, bestLoc, 8, Scalar(255, 255, 255), 2, LINE_AA);
        putText(colorScoreMap, m.name, Point(10, 25), FONT_HERSHEY_SIMPLEX, 0.65,
                Scalar(255, 255, 255), 2, LINE_AA);

        imwrite("output_images/skor_" + to_string(i + 1) + "_" + m.name + ".jpg", colorScoreMap);
        scorePanels.push_back(colorScoreMap);
    }

    // 4. Altı skor haritasını yan yana tek şerit halinde birleştir
    Mat allScoresSideBySide;
    hconcat(scorePanels, allScoresSideBySide);
    imwrite("output_images/1_alti_skor_haritasi_yan_yana.jpg", allScoresSideBySide);

    // Okunabilirliği artırmak için 2x3 ızgara (grid) görünümlerini de oluştur
    Mat scoreRow1, scoreRow2, scoreGrid2x3;
    hconcat(vector<Mat>{scorePanels[0], scorePanels[1], scorePanels[2]}, scoreRow1);
    hconcat(vector<Mat>{scorePanels[3], scorePanels[4], scorePanels[5]}, scoreRow2);
    vconcat(vector<Mat>{scoreRow1, scoreRow2}, scoreGrid2x3);
    imwrite("output_images/2_alti_skor_haritasi_2x3_izgara.jpg", scoreGrid2x3);

    Mat detRow1, detRow2, detGrid2x3;
    hconcat(vector<Mat>{detectionPanels[0], detectionPanels[1], detectionPanels[2]}, detRow1);
    hconcat(vector<Mat>{detectionPanels[3], detectionPanels[4], detectionPanels[5]}, detRow2);
    vconcat(vector<Mat>{detRow1, detRow2}, detGrid2x3);
    imwrite("output_images/3_alti_yontem_tespit_2x3_izgara.jpg", detGrid2x3);

    cout << "======================================================================================" << endl;
    cout << "Tum tespit gorselleri ve yan yana skor haritalari output_images klasorune kaydedildi." << endl;

    return 0;
}