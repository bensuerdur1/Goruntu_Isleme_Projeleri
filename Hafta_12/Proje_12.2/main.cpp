#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>
#include <iomanip>
#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>

using namespace std;
using namespace cv;

struct PocketGroundTruth {
    int satir = 0;
    int sutun = 0;
    Point merkez{0, 0};
    string rawDurum;        // JSON'daki ham "durum" alanı ("dolu", "bos", "kusurlu")
    int aciDerece = 0;      // JSON'daki "aci_derece" (varsa)
    string expectedLabel;   // Standart 4 sınıf: "dogru", "bos", "ters/egik", "kusurlu"
};

struct PocketReport {
    int satir = 0;
    int sutun = 0;
    Point merkez{0, 0};
    float score0 = 0.0f;         // 0 derece (düz) TM_CCOEFF_NORMED skoru
    float bestRotScore = 0.0f;   // En iyi açıdaki döndürülmüş şablon skoru
    int bestAngle = 0;           // Tespit edilen açı sapması (derece)
    int edgePixels = 0;          // Cep iç bölgesindeki kenar piksel yoğunluğu
    string predictedLabel;       // "dogru", "bos", "ters/egik", "kusurlu"
    string expectedLabel;        // JSON'dan gelen beklenen etiket
    bool isMatch = false;
};

// Harici kütüphane gerektirmeden *_dogru_cevap.json dosyalarındaki cep listesini okur
vector<PocketGroundTruth> parseGroundTruthJson(const string& jsonPath) {
    vector<PocketGroundTruth> pockets;
    ifstream file(jsonPath);
    if (!file.is_open()) {
        cout << "Uyari: " << jsonPath << " acilamadi, varsayilan 4x6 izgara kullaniliyor." << endl;
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 6; ++c) {
                PocketGroundTruth gt;
                gt.satir = r;
                gt.sutun = c;
                gt.merkez = Point(100 + c * 110, 100 + r * 110);
                gt.expectedLabel = "dogru";
                pockets.push_back(gt);
            }
        }
        return pockets;
    }

    stringstream buffer;
    buffer << file.rdbuf();
    string text = buffer.str();

    size_t ceplerPos = text.find("\"cepler\"");
    if (ceplerPos == string::npos) return pockets;

    size_t arrStart = text.find('[', ceplerPos);
    if (arrStart == string::npos) return pockets;

    auto extractIntAfter = [](const string& block, const string& key, int defaultVal) -> int {
        size_t pos = block.find(key);
        if (pos == string::npos) return defaultVal;
        pos += key.size();
        while (pos < block.size() && (block[pos] == ':' || isspace(static_cast<unsigned char>(block[pos])))) {
            pos++;
        }
        size_t endPos = pos;
        if (endPos < block.size() && (block[endPos] == '-' || block[endPos] == '+')) endPos++;
        while (endPos < block.size() && isdigit(static_cast<unsigned char>(block[endPos]))) {
            endPos++;
        }
        if (endPos == pos) return defaultVal;
        return stoi(block.substr(pos, endPos - pos));
    };

    size_t idx = arrStart + 1;
    while (idx < text.size()) {
        if (text[idx] == ']') break;
        if (text[idx] == '{') {
            size_t objEnd = text.find('}', idx);
            if (objEnd == string::npos) break;
            string obj = text.substr(idx, objEnd - idx + 1);

            PocketGroundTruth gt;
            gt.satir = extractIntAfter(obj, "\"satir\"", 0);
            gt.sutun = extractIntAfter(obj, "\"sutun\"", 0);
            gt.aciDerece = extractIntAfter(obj, "\"aci_derece\"", 0);

            // "merkez_xy": [x, y] değerlerini oku
            size_t mPos = obj.find("\"merkez_xy\"");
            if (mPos != string::npos) {
                size_t b1 = obj.find('[', mPos);
                size_t comma = obj.find(',', b1);
                size_t b2 = obj.find(']', comma);
                if (b1 != string::npos && comma != string::npos && b2 != string::npos) {
                    gt.merkez.x = stoi(obj.substr(b1 + 1, comma - b1 - 1));
                    gt.merkez.y = stoi(obj.substr(comma + 1, b2 - comma - 1));
                }
            }

            // "durum": "..." değerini oku
            size_t dPos = obj.find("\"durum\"");
            if (dPos != string::npos) {
                size_t colon = obj.find(':', dPos);
                size_t q1 = obj.find('"', colon + 1);
                size_t q2 = obj.find('"', q1 + 1);
                if (q1 != string::npos && q2 != string::npos) {
                    gt.rawDurum = obj.substr(q1 + 1, q2 - q1 - 1);
                }
            }

            if (gt.rawDurum == "bos") {
                gt.expectedLabel = "bos";
            } else if (gt.rawDurum == "kusurlu") {
                gt.expectedLabel = "kusurlu";
            } else if (gt.aciDerece != 0) {
                gt.expectedLabel = "ters/egik";
            } else {
                gt.expectedLabel = "dogru";
            }

            pockets.push_back(gt);
            idx = objEnd + 1;
        } else {
            idx++;
        }
    }
    return pockets;
}

// Verilen eşik değeri için TM_CCOEFF_NORMED + cv::dnn::NMSBoxes çalıştırır
vector<Rect> detectWithNMS(const Mat& fixtureImg, const Mat& templImg,
                           float scoreThresh, float nmsThresh,
                           vector<float>& outScores, Mat* outScoreMap = nullptr) {
    Mat scoreMap;
    matchTemplate(fixtureImg, templImg, scoreMap, TM_CCOEFF_NORMED);
    if (outScoreMap != nullptr) {
        *outScoreMap = scoreMap.clone();
    }

    vector<Rect> candidateBoxes;
    vector<float> candidateScores;

    for (int r = 0; r < scoreMap.rows; ++r) {
        const float* rowPtr = scoreMap.ptr<float>(r);
        for (int c = 0; c < scoreMap.cols; ++c) {
            float sc = rowPtr[c];
            if (sc >= scoreThresh) {
                candidateBoxes.emplace_back(c, r, templImg.cols, templImg.rows);
                candidateScores.push_back(sc);
            }
        }
    }

    vector<int> keepIndices;
    if (!candidateBoxes.empty()) {
        dnn::NMSBoxes(candidateBoxes, candidateScores, scoreThresh, nmsThresh, keepIndices);
    }

    vector<Rect> finalBoxes;
    outScores.clear();
    for (int idx : keepIndices) {
        finalBoxes.push_back(candidateBoxes[idx]);
        outScores.push_back(candidateScores[idx]);
    }
    return finalBoxes;
}

// Şablonu belirli bir açı (derece) kadar döndürür
// Şablonu belirli bir açı (derece) kadar döndürür (OpenCV 5 uyumlu 2x3 afin matris)
Mat rotateTemplate(const Mat& src, double angleDeg) {
    double rad = angleDeg * CV_PI / 180.0;
    double alpha = cos(rad);
    double beta  = sin(rad);
    double cx = src.cols / 2.0;
    double cy = src.rows / 2.0;

    Mat rotMat = (Mat_<double>(2, 3) <<
        alpha,  beta, (1.0 - alpha) * cx - beta * cy,
       -beta,  alpha, beta * cx + (1.0 - alpha) * cy
    );

    Mat rotated;
    warpAffine(src, rotated, rotMat, src.size(), INTER_LINEAR, BORDER_REPLICATE);
    return rotated;
}

// Tek bir fikstürdeki tüm 24 cebi inceler, sınıflandırır ve JSON ile karşılaştırır
void analyzeFixture(const string& title, const string& imgPath, const string& jsonPath,
                    const Mat& templImg, const string& outputPrefix) {
    Mat fixtureImg = imread(imgPath, IMREAD_COLOR);
    if (fixtureImg.empty()) {
        cout << "Hata: " << imgPath << " okunamadi!" << endl;
        return;
    }

    vector<PocketGroundTruth> gtList = parseGroundTruthJson(jsonPath);

    // 1. Sıkı eşik (0.80) + NMSBoxes ile doğru yönlü ve sağlam parçaları tespit et
    float strictThresh = 0.89f;
    float nmsThresh    = 0.30f;
    vector<float> nmsScores;
    Mat scoreMap;
    vector<Rect> detectedBoxes = detectWithNMS(fixtureImg, templImg, strictThresh, nmsThresh, nmsScores, &scoreMap);

    // 2. Her cep için lokal korelasyon skoru ve iç kenar yoğunluğu hesapla
    Mat fixtureGray, fixtureEdges;
    cvtColor(fixtureImg, fixtureGray, COLOR_BGR2GRAY);
    Canny(fixtureGray, fixtureEdges, 50, 150);

    vector<PocketReport> reports(gtList.size());
    int minEdgeCount = INT_MAX;
    int maxEdgeCount = 0;

    for (size_t i = 0; i < gtList.size(); ++i) {
        reports[i].satir = gtList[i].satir;
        reports[i].sutun = gtList[i].sutun;
        reports[i].merkez = gtList[i].merkez;
        reports[i].expectedLabel = gtList[i].expectedLabel;

        // Cep merkezine karşılık gelen şablon sol-üst köşesi etrafında ±6 px lokal maksimum skoru al
        int topLeftX = gtList[i].merkez.x - templImg.cols / 2;
        int topLeftY = gtList[i].merkez.y - templImg.rows / 2;
        float localMaxScore = -1.0f;
        for (int dy = -6; dy <= 6; ++dy) {
            for (int dx = -6; dx <= 6; ++dx) {
                int sy = topLeftY + dy;
                int sx = topLeftX + dx;
                if (sy >= 0 && sy < scoreMap.rows && sx >= 0 && sx < scoreMap.cols) {
                    localMaxScore = max(localMaxScore, scoreMap.at<float>(sy, sx));
                }
            }
        }
        reports[i].score0 = localMaxScore;

        // Cep merkezindeki iç bölgede kenar piksel sayısını ölç (boş cep ayrımı için)
        int innerHalfW = static_cast<int>(templImg.cols * 0.32);
        int innerHalfH = static_cast<int>(templImg.rows * 0.32);
        Rect innerRoi(
            max(0, gtList[i].merkez.x - innerHalfW),
            max(0, gtList[i].merkez.y - innerHalfH),
            min(fixtureEdges.cols - max(0, gtList[i].merkez.x - innerHalfW), 2 * innerHalfW),
            min(fixtureEdges.rows - max(0, gtList[i].merkez.y - innerHalfH), 2 * innerHalfH)
        );
        int edges = countNonZero(fixtureEdges(innerRoi));
        reports[i].edgePixels = edges;
        minEdgeCount = min(minEdgeCount, edges);
        maxEdgeCount = max(maxEdgeCount, edges);
    }

    // Boş cep eşiği: en düşük kenar yoğunluğuna yakın cepler boş kabul edilir
    int emptyEdgeThresh = minEdgeCount + static_cast<int>(0.22 * (maxEdgeCount - minEdgeCount));

    // 3. Her cebi 4 sınıfa ayır: "dogru", "bos", "ters/egik", "kusurlu"
    int countDogru = 0, countBos = 0, countTersEgik = 0, countKusurlu = 0;
    int correctPredictions = 0;

    Mat annotatedImg = fixtureImg.clone();

    for (size_t i = 0; i < reports.size(); ++i) {
        auto& rep = reports[i];

        // NMSBoxes çıktılarında bu cep merkezine (<= 22 px) denk gelen bir kutu var mı?
        bool matchedByNMS = false;
        for (size_t b = 0; b < detectedBoxes.size(); ++b) {
            Point boxCenter(detectedBoxes[b].x + detectedBoxes[b].width / 2,
                            detectedBoxes[b].y + detectedBoxes[b].height / 2);
            double dist = norm(boxCenter - rep.merkez);
            if (dist <= 22.0) {
                matchedByNMS = true;
                break;
            }
        }

        if (matchedByNMS) {
            rep.predictedLabel = "dogru";
            rep.bestRotScore = rep.score0;
            rep.bestAngle = 0;
            countDogru++;
        } else if (rep.edgePixels <= emptyEdgeThresh) {
            rep.predictedLabel = "bos";
            countBos++;
        } else {
            // Cep dolu ama 0.80 eşiğini geçemedi -> Dönük (ters/eğik) mü yoksa kusurlu mu kontrol et
            int pad = 6;
            int roiW = templImg.cols + 2 * pad;
            int roiH = templImg.rows + 2 * pad;
            int rx = max(0, min(fixtureImg.cols - roiW, rep.merkez.x - roiW / 2));
            int ry = max(0, min(fixtureImg.rows - roiH, rep.merkez.y - roiH / 2));
            Mat pocketPatch = fixtureImg(Rect(rx, ry, roiW, roiH));

            float maxRotScore = -1.0f;
            int bestAng = 0;

            for (int ang = -180; ang < 180; ang += 2) {
                if (abs(ang) < 4) continue; // 0 derece zaten yukarıda test edildi
                Mat rotTempl = rotateTemplate(templImg, static_cast<double>(ang));
                Mat rotRes;
                matchTemplate(pocketPatch, rotTempl, rotRes, TM_CCOEFF_NORMED);
                double minV = 0.0, maxV = 0.0;
                minMaxLoc(rotRes, &minV, &maxV);
                if (static_cast<float>(maxV) > maxRotScore) {
                    maxRotScore = static_cast<float>(maxV);
                    bestAng = ang;
                }
            }

            rep.bestRotScore = maxRotScore;
            rep.bestAngle = bestAng;

            if (maxRotScore >= 0.78f) {
                rep.predictedLabel = "ters/egik";
                countTersEgik++;
            } else {
                rep.predictedLabel = "kusurlu";
                countKusurlu++;
            }
        }

        rep.isMatch = (rep.predictedLabel == rep.expectedLabel);
        if (rep.isMatch) correctPredictions++;

        // Görsel üzerine sınıf rengine göre kutu ve etiket çiz
        Scalar color;
        if (rep.predictedLabel == "dogru")          color = Scalar(0, 220, 0);     // Yeşil
        else if (rep.predictedLabel == "bos")       color = Scalar(180, 180, 180); // Gri
        else if (rep.predictedLabel == "ters/egik") color = Scalar(0, 165, 255);   // Turuncu
        else                                        color = Scalar(0, 0, 255);     // Kırmızı (kusurlu)

        Rect drawBox(rep.merkez.x - templImg.cols / 2, rep.merkez.y - templImg.rows / 2,
                     templImg.cols, templImg.rows);
        rectangle(annotatedImg, drawBox, color, 2);
        putText(annotatedImg, rep.predictedLabel, Point(drawBox.x + 4, drawBox.y + 18),
                FONT_HERSHEY_SIMPLEX, 0.45, color, 2, LINE_AA);
    }

    imwrite("output_images/" + outputPrefix + "_durum_raporu.jpg", annotatedImg);

    // 4. Konsol Raporunu Yazdır
    cout << "==========================================================================================" << endl;
    cout << title << " (" << imgPath << ")" << endl;
    cout << "==========================================================================================" << endl;
    cout << left << setw(10) << "Cep(S,Su)"
         << " | " << setw(11) << "Merkez XY"
         << " | " << setw(9)  << "Skor(0)"
         << " | " << setw(12) << "RotSkor/Aci"
         << " | " << setw(12) << "Tahmin"
         << " | " << setw(12) << "JSON Cevap"
         << " | " << "Eslesme" << endl;
    cout << "------------------------------------------------------------------------------------------" << endl;

    for (const auto& rep : reports) {
        string rotInfo = (rep.predictedLabel == "ters/egik")
                             ? (to_string(rep.bestAngle) + " deg")
                             : "-";
        cout << "(" << rep.satir << "," << rep.sutun << ")      "
             << " | (" << setw(3) << rep.merkez.x << "," << setw(3) << rep.merkez.y << ")"
             << " | " << fixed << setprecision(3) << setw(9) << rep.score0
             << " | " << setw(12) << rotInfo
             << " | " << setw(12) << rep.predictedLabel
             << " | " << setw(12) << rep.expectedLabel
             << " | " << (rep.isMatch ? "DOGRU" : "FARKLI") << endl;
    }

    cout << "------------------------------------------------------------------------------------------" << endl;
    cout << "Ozet -> Dogru: " << countDogru
         << " | Bos: " << countBos
         << " | Ters/Egik: " << countTersEgik
         << " | Kusurlu: " << countKusurlu << endl;
    cout << "JSON Karsilastirma Basarisi: " << correctPredictions << " / " << reports.size()
         << " (%" << fixed << setprecision(1) << (100.0 * correctPredictions / reports.size()) << ")" << endl;
    cout << "==========================================================================================" << endl << endl;
}

int main() {
    Mat templImg = imread("input_images/sablon_parca.png", IMREAD_COLOR);
    if (templImg.empty()) {
        cout << "Hata: input_images/sablon_parca.png okunamadi!" << endl;
        return -1;
    }

    // 1. Fikstür A ve Fikstür B üzerinde tüm 24 cebi sınıflandır ve JSON ile karşılaştır
    analyzeFixture("FIKSTUR A DOLULUK VE KALITE RAPORU",
                   "input_images/fikstur_A.png",
                   "input_images/fikstur_A_dogru_cevap.json",
                   templImg, "1_fikstur_A");

    analyzeFixture("FIKSTUR B DOLULUK VE KALITE RAPORU",
                   "input_images/fikstur_B.png",
                   "input_images/fikstur_B_dogru_cevap.json",
                   templImg, "2_fikstur_B");

    // 2. fikstur_B üzerinde 0.6 vs 0.8 eşiklerinin NMSBoxes ile karşılaştırması
    Mat fiksturB = imread("input_images/fikstur_B.png", IMREAD_COLOR);
    vector<PocketGroundTruth> gtB = parseGroundTruthJson("input_images/fikstur_B_dogru_cevap.json");

    vector<float> scores06, scores08;
    vector<Rect> boxes06 = detectWithNMS(fiksturB, templImg, 0.60f, 0.30f, scores06);
    vector<Rect> boxes08 = detectWithNMS(fiksturB, templImg, 0.80f, 0.30f, scores08);

    Mat vis06 = fiksturB.clone();
    for (size_t i = 0; i < boxes06.size(); ++i) {
        rectangle(vis06, boxes06[i], Scalar(0, 165, 255), 2);
        putText(vis06, format("%.2f", scores06[i]), Point(boxes06[i].x + 4, boxes06[i].y + 18),
                FONT_HERSHEY_SIMPLEX, 0.45, Scalar(0, 165, 255), 2, LINE_AA);
    }
    putText(vis06, "Esik = 0.60 | Tespit: " + to_string(boxes06.size()) + " parca",
            Point(15, 28), FONT_HERSHEY_SIMPLEX, 0.70, Scalar(0, 165, 255), 2, LINE_AA);

    Mat vis08 = fiksturB.clone();
    for (size_t i = 0; i < boxes08.size(); ++i) {
        rectangle(vis08, boxes08[i], Scalar(0, 220, 0), 2);
        putText(vis08, format("%.2f", scores08[i]), Point(boxes08[i].x + 4, boxes08[i].y + 18),
                FONT_HERSHEY_SIMPLEX, 0.45, Scalar(0, 220, 0), 2, LINE_AA);
    }
    putText(vis08, "Esik = 0.80 | Tespit: " + to_string(boxes08.size()) + " parca",
            Point(15, 28), FONT_HERSHEY_SIMPLEX, 0.70, Scalar(0, 220, 0), 2, LINE_AA);

    Mat sideBySide;
    hconcat(vector<Mat>{vis06, vis08}, sideBySide);
    imwrite("output_images/3_fikstur_B_esik_0.6_vs_0.8.jpg", sideBySide);

    cout << "==========================================================================================" << endl;
    cout << "FIKSTUR B UZERINDE ESIK = 0.60 VE ESIK = 0.80 KARSILASTIRMASI (NMSBoxes Sonrasi)" << endl;
    cout << "==========================================================================================" << endl;
    cout << "JSON Beklenen Dogru Yonlu Parca Sayisi : 17" << endl;
    cout << "Esik = 0.60 ile NMSBoxes Tespit Sayisi : " << boxes06.size() << endl;
    cout << "Esik = 0.80 ile NMSBoxes Tespit Sayisi : " << boxes08.size() << endl;
    cout << "Karsilastirma gorseli output_images/3_fikstur_B_esik_0.6_vs_0.8.jpg olarak kaydedildi." << endl;

    return 0;
}