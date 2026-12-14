#include <iostream>
#include <vector>
#include <string>
#include <iomanip>
#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>

using namespace std;
using namespace cv;

struct ScaleTestResult {
    string label;
    double scaleFactor;
    Size tmplSize;
    double maxScore;
    Point bestLoc;
    int detectedCount;
    Mat visImage;
};

ScaleTestResult runTemplateScaleTest(const Mat& scene, const Mat& tmpl,
                                       const string& label, double scaleFactor,
                                       float scoreThresh = 0.80f, float nmsThresh = 0.30f) {
    ScaleTestResult res;
    res.label = label;
    res.scaleFactor = scaleFactor;
    res.tmplSize = tmpl.size();

    Mat scoreMap;
    matchTemplate(scene, tmpl, scoreMap, TM_CCOEFF_NORMED);

    double minVal = 0.0;
    minMaxLoc(scoreMap, &minVal, &res.maxScore, nullptr, &res.bestLoc);

    vector<Rect> candBoxes;
    vector<float> candScores;
    for (int r = 0; r < scoreMap.rows; ++r) {
        const float* rowPtr = scoreMap.ptr<float>(r);
        for (int c = 0; c < scoreMap.cols; ++c) {
            if (rowPtr[c] >= scoreThresh) {
                candBoxes.emplace_back(c, r, tmpl.cols, tmpl.rows);
                candScores.push_back(rowPtr[c]);
            }
        }
    }

    vector<int> keepIdx;
    if (!candBoxes.empty()) {
        dnn::NMSBoxes(candBoxes, candScores, scoreThresh, nmsThresh, keepIdx);
    }
    res.detectedCount = static_cast<int>(keepIdx.size());

    // Görselleştirme
    res.visImage = scene.clone();
    if (!keepIdx.empty()) {
        for (int idx : keepIdx) {
            Rect box = candBoxes[idx];
            rectangle(res.visImage, box, Scalar(0, 220, 0), 2);
            putText(res.visImage, format("%.2f", candScores[idx]),
                    Point(box.x + 4, box.y + 18),
                    FONT_HERSHEY_SIMPLEX, 0.45, Scalar(0, 220, 0), 2, LINE_AA);
        }
    } else {
        // Eşik üstü tespit yoksa en yüksek skorlu konumu kırmızı kutu ile göster
        Rect bestBox(res.bestLoc.x, res.bestLoc.y, tmpl.cols, tmpl.rows);
        rectangle(res.visImage, bestBox, Scalar(0, 0, 255), 2);
        putText(res.visImage, format("Max: %.2f", res.maxScore),
                Point(bestBox.x + 4, bestBox.y + 18),
                FONT_HERSHEY_SIMPLEX, 0.45, Scalar(0, 0, 255), 2, LINE_AA);
    }

    putText(res.visImage, format("%s | Max: %.3f | Tespit: %d", label.c_str(), res.maxScore, res.detectedCount),
            Point(14, 30), FONT_HERSHEY_SIMPLEX, 0.62, Scalar(255, 220, 0), 2, LINE_AA);

    return res;
}

int main() {
    Mat scene  = imread("input_images/fikstur_A.png", IMREAD_COLOR);
    Mat sablon = imread("input_images/sablon_parca.png", IMREAD_COLOR);

    if (scene.empty() || sablon.empty()) {
        cout << "Hata: input_images klasorundeki goruntuler okunamadi!" << endl;
        return -1;
    }

    // Şablonu %10 küçült (%90) ve %10 büyüt (%110)
    Mat sablonKucuk, sablonBuyuk;
    resize(sablon, sablonKucuk, Size(), 0.90, 0.90, INTER_AREA);
    resize(sablon, sablonBuyuk, Size(), 1.10, 1.10, INTER_CUBIC);

    vector<ScaleTestResult> results;
    results.push_back(runTemplateScaleTest(scene, sablonKucuk, "%90 (-10% Kucuk)", 0.90));
    results.push_back(runTemplateScaleTest(scene, sablon,      "%100 (Orijinal)",   1.00));
    results.push_back(runTemplateScaleTest(scene, sablonBuyuk, "%110 (+10% Buyuk)", 1.10));

    cout << "=========================================================================================" << endl;
    cout << "HAFTA 13 - GOREV 1: SABLON OLCEK DEGISIMI (-%10 / %100 / +%10) KARSILASTIRMASI" << endl;
    cout << "=========================================================================================" << endl;
    cout << left << setw(20) << "Olcek"
         << " | " << setw(15) << "Sablon Boyutu"
         << " | " << setw(14) << "Max Skor"
         << " | " << setw(16) << "En Iyi Konum"
         << " | " << "Tespit (Esik=0.80)" << endl;
    cout << "-----------------------------------------------------------------------------------------" << endl;

    for (const auto& r : results) {
        string sizeStr = to_string(r.tmplSize.width) + "x" + to_string(r.tmplSize.height);
        string locStr  = "(" + to_string(r.bestLoc.x) + ", " + to_string(r.bestLoc.y) + ")";
        cout << left << setw(20) << r.label
             << " | " << setw(15) << sizeStr
             << " | " << fixed << setprecision(4) << setw(14) << r.maxScore
             << " | " << setw(16) << locStr
             << " | " << r.detectedCount << endl;
    }
    cout << "=========================================================================================" << endl;

    Mat combined;
    hconcat(vector<Mat>{results[0].visImage, results[1].visImage, results[2].visImage}, combined);
    imwrite("output_images/1_olcek_karsilastirma.jpg", combined);
    cout << "Gorsel cikti output_images/1_olcek_karsilastirma.jpg olarak kaydedildi." << endl;

    return 0;
}