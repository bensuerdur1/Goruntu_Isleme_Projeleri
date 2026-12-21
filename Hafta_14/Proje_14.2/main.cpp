#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>
#include <opencv2/opencv.hpp>

namespace fs = std::filesystem;
using namespace std;
using namespace cv;

// Sabit öznitelik boyutları
constexpr int TARGET_SIZE = 128;
constexpr int COLOR_BINS_PER_CHANNEL = 32;
constexpr int COLOR_DIM = COLOR_BINS_PER_CHANNEL * 3; // 96
constexpr int LBP_DIM = 256;                          // 256
constexpr int HOG_CELL_SIZE = 16;                     // 128 / 16 = 8x8 hücre
constexpr int HOG_BINS = 9;                           // 0-180 derece, 20 deg/bin
constexpr int HOG_CELLS_X = TARGET_SIZE / HOG_CELL_SIZE;
constexpr int HOG_CELLS_Y = TARGET_SIZE / HOG_CELL_SIZE;
constexpr int HOG_DIM = (HOG_CELLS_X - 1) * (HOG_CELLS_Y - 1) * 4 * HOG_BINS; // 7*7*36 = 1764
constexpr int TOTAL_DIM = COLOR_DIM + LBP_DIM + HOG_DIM; // 2116

struct ManifestEntry {
    string split;
    string className;
    string filename;
    fs::path fullPath;
};

struct FeatureNorms {
    double color = 0.0;
    double lbp = 0.0;
    double hog = 0.0;
    double combined = 0.0;
};

double computeL2Norm(const vector<float>& vec) {
    double sumSq = 0.0;
    for (float v : vec) {
        sumSq += static_cast<double>(v) * static_cast<double>(v);
    }
    return sqrt(sumSq);
}

void l2Normalize(vector<float>& vec, double eps = 1e-12) {
    double norm = computeL2Norm(vec);
    if (norm > eps) {
        float invNorm = static_cast<float>(1.0 / norm);
        for (float& v : vec) {
            v *= invNorm;
        }
    }
}

// 1. RENK HİSTOGRAMI (BGR, kanal başı 32 bin -> 96 boyut, L2-normalize)
vector<float> extractColorHistFeature(const Mat& bgr128) {
    vector<Mat> bgrPlanes;
    split(bgr128, bgrPlanes);

    float range[] = {0.0f, 256.0f};
    const float* histRange[] = {range};
    int bins = COLOR_BINS_PER_CHANNEL;

    Mat histB, histG, histR;
    calcHist(&bgrPlanes[0], 1, 0, Mat(), histB, 1, &bins, histRange, true, false);
    calcHist(&bgrPlanes[1], 1, 0, Mat(), histG, 1, &bins, histRange, true, false);
    calcHist(&bgrPlanes[2], 1, 0, Mat(), histR, 1, &bins, histRange, true, false);

    vector<float> feat;
    feat.reserve(COLOR_DIM);
    feat.insert(feat.end(), histB.begin<float>(), histB.end<float>());
    feat.insert(feat.end(), histG.begin<float>(), histG.end<float>());
    feat.insert(feat.end(), histR.begin<float>(), histR.end<float>());

    l2Normalize(feat);
    return feat;
}

// 2. LBP (8-komşuluklu, R=1 -> 256 boyut, L2-normalize)
vector<float> extractLBPFeature(const Mat& gray128, Mat* lbpMapOut = nullptr) {
    vector<float> hist(LBP_DIM, 0.0f);
    if (lbpMapOut != nullptr) {
        *lbpMapOut = Mat::zeros(gray128.size(), CV_8UC1);
    }

    for (int y = 1; y < gray128.rows - 1; ++y) {
        for (int x = 1; x < gray128.cols - 1; ++x) {
            uchar c = gray128.at<uchar>(y, x);
            unsigned char code = 0;
            code |= static_cast<unsigned char>(gray128.at<uchar>(y - 1, x - 1) >= c) << 7;
            code |= static_cast<unsigned char>(gray128.at<uchar>(y - 1, x)     >= c) << 6;
            code |= static_cast<unsigned char>(gray128.at<uchar>(y - 1, x + 1) >= c) << 5;
            code |= static_cast<unsigned char>(gray128.at<uchar>(y,     x + 1) >= c) << 4;
            code |= static_cast<unsigned char>(gray128.at<uchar>(y + 1, x + 1) >= c) << 3;
            code |= static_cast<unsigned char>(gray128.at<uchar>(y + 1, x)     >= c) << 2;
            code |= static_cast<unsigned char>(gray128.at<uchar>(y + 1, x - 1) >= c) << 1;
            code |= static_cast<unsigned char>(gray128.at<uchar>(y,     x - 1) >= c) << 0;

            hist[code] += 1.0f;
            if (lbpMapOut != nullptr) {
                lbpMapOut->at<uchar>(y, x) = code;
            }
        }
    }

    l2Normalize(hist);
    return hist;
}

// 3. HoG (16x16 hücre, 2x2 hücre blok, 9 yönsüz açı bin, L2-Hys -> 1764 boyut, L2-normalize)
vector<float> extractHoGFeature(const Mat& gray128, Mat* magMapOut = nullptr) {
    Mat grayF;
    gray128.convertTo(grayF, CV_32F, 1.0 / 255.0);

    Mat gx, gy;
    Sobel(grayF, gx, CV_32F, 1, 0, 1); // [-1, 0, 1] yatay türev
    Sobel(grayF, gy, CV_32F, 0, 1, 1); // [-1, 0, 1]^T dikey türev

    Mat mag, angle;
    cartToPolar(gx, gy, mag, angle, true); // angle: [0, 360) derece

    if (magMapOut != nullptr) {
        normalize(mag, *magMapOut, 0, 255, NORM_MINMAX, CV_8U);
    }

    vector<float> cellHists(HOG_CELLS_Y * HOG_CELLS_X * HOG_BINS, 0.0f);
    const float binWidth = 180.0f / static_cast<float>(HOG_BINS);

    for (int cy = 0; cy < HOG_CELLS_Y; ++cy) {
        for (int cx = 0; cx < HOG_CELLS_X; ++cx) {
            int baseIdx = (cy * HOG_CELLS_X + cx) * HOG_BINS;
            for (int dy = 0; dy < HOG_CELL_SIZE; ++dy) {
                int y = cy * HOG_CELL_SIZE + dy;
                for (int dx = 0; dx < HOG_CELL_SIZE; ++dx) {
                    int x = cx * HOG_CELL_SIZE + dx;
                    float m = mag.at<float>(y, x);
                    float ang = angle.at<float>(y, x);
                    if (ang >= 180.0f) ang -= 180.0f;
                    if (ang < 0.0f || ang >= 180.0f) ang = 0.0f;

                    float binPos = ang / binWidth;
                    if (binPos >= static_cast<float>(HOG_BINS)) binPos = 0.0f;

                    int bin0 = static_cast<int>(floor(binPos));
                    int bin1 = (bin0 + 1) % HOG_BINS;
                    float w1 = binPos - static_cast<float>(bin0);
                    float w0 = 1.0f - w1;

                    cellHists[baseIdx + bin0] += m * w0;
                    cellHists[baseIdx + bin1] += m * w1;
                }
            }
        }
    }

    vector<float> hogVec;
    hogVec.reserve(HOG_DIM);
    const float epsSq = 1e-6f * 1e-6f;

    // 2x2 hücre blok üzerinde L2-Hys normalizasyonu
    for (int by = 0; by < HOG_CELLS_Y - 1; ++by) {
        for (int bx = 0; bx < HOG_CELLS_X - 1; ++bx) {
            float block[4 * HOG_BINS];
            int k = 0;
            double sumSq = 0.0;

            for (int dy = 0; dy < 2; ++dy) {
                for (int dx = 0; dx < 2; ++dx) {
                    int baseIdx = ((by + dy) * HOG_CELLS_X + (bx + dx)) * HOG_BINS;
                    for (int b = 0; b < HOG_BINS; ++b) {
                        float val = cellHists[baseIdx + b];
                        block[k++] = val;
                        sumSq += static_cast<double>(val) * static_cast<double>(val);
                    }
                }
            }

            float norm1 = static_cast<float>(sqrt(sumSq + epsSq));
            double sumSq2 = 0.0;
            for (int i = 0; i < 4 * HOG_BINS; ++i) {
                block[i] = min(block[i] / norm1, 0.2f);
                sumSq2 += static_cast<double>(block[i]) * static_cast<double>(block[i]);
            }

            float norm2 = static_cast<float>(sqrt(sumSq2 + epsSq));
            for (int i = 0; i < 4 * HOG_BINS; ++i) {
                hogVec.push_back(block[i] / norm2);
            }
        }
    }

    l2Normalize(hogVec);
    return hogVec;
}

// 3 özniteliği ayrı ayrı normalize edip uç uca birleştirir
vector<float> extractCombinedFeature(const Mat& bgr128,
                                     FeatureNorms* normsOut = nullptr,
                                     Mat* grayOut = nullptr,
                                     Mat* lbpMapOut = nullptr,
                                     Mat* hogMagOut = nullptr) {
    Mat gray128;
    cvtColor(bgr128, gray128, COLOR_BGR2GRAY);
    if (grayOut != nullptr) {
        *grayOut = gray128.clone();
    }

    vector<float> fColor = extractColorHistFeature(bgr128);
    vector<float> fLbp   = extractLBPFeature(gray128, lbpMapOut);
    vector<float> fHog   = extractHoGFeature(gray128, hogMagOut);

    if (normsOut != nullptr) {
        normsOut->color = computeL2Norm(fColor);
        normsOut->lbp   = computeL2Norm(fLbp);
        normsOut->hog   = computeL2Norm(fHog);
    }

    vector<float> combined;
    combined.reserve(TOTAL_DIM);
    combined.insert(combined.end(), fColor.begin(), fColor.end());
    combined.insert(combined.end(), fLbp.begin(), fLbp.end());
    combined.insert(combined.end(), fHog.begin(), fHog.end());

    // Birleşik vektörün tamamını birim uzunluğa ölçekle
    l2Normalize(combined);
    if (normsOut != nullptr) {
        normsOut->combined = computeL2Norm(combined);
    }
    return combined;
}

Mat resizeToFixed(const Mat& src) {
    Mat bgr = src;
    if (src.channels() == 1) {
        cvtColor(src, bgr, COLOR_GRAY2BGR);
    }
    int interp = (bgr.cols > TARGET_SIZE && bgr.rows > TARGET_SIZE) ? INTER_AREA : INTER_LINEAR;
    Mat resized;
    resize(bgr, resized, Size(TARGET_SIZE, TARGET_SIZE), 0, 0, interp);
    return resized;
}

vector<ManifestEntry> readManifest(const fs::path& csvPath, const fs::path& baseDir) {
    vector<ManifestEntry> entries;
    ifstream in(csvPath);
    if (!in.is_open()) {
        return entries;
    }

    string line;
    bool isHeader = true;
    while (getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        if (isHeader) {
            isHeader = false;
            continue;
        }

        stringstream ss(line);
        string split, cls, fname, relPath;
        if (!getline(ss, split, ',') ||
            !getline(ss, cls, ',') ||
            !getline(ss, fname, ',') ||
            !getline(ss, relPath)) {
            continue;
        }

        entries.push_back({split, cls, fname, baseDir / relPath});
    }
    return entries;
}

bool buildFeatureDataset(const vector<ManifestEntry>& entries,
                         const map<string, int>& classToId,
                         Mat& outFeatures,
                         Mat& outLabels,
                         int& outNonFiniteCount) {
    vector<vector<float>> allRows;
    vector<int32_t> allLabels;
    allRows.reserve(entries.size());
    allLabels.reserve(entries.size());
    outNonFiniteCount = 0;

    for (const auto& entry : entries) {
        auto it = classToId.find(entry.className);
        if (it == classToId.end()) {
            cerr << "HATA: Tanimsiz sinif adi -> " << entry.className << endl;
            return false;
        }

        Mat img = imread(entry.fullPath.string(), IMREAD_COLOR);
        if (img.empty()) {
            cerr << "UYARI: Goruntu okunamadi, atlaniyor -> " << entry.fullPath << endl;
            continue;
        }

        Mat roi = resizeToFixed(img);
        vector<float> feat = extractCombinedFeature(roi);
        if (static_cast<int>(feat.size()) != TOTAL_DIM) {
            cerr << "HATA: Beklenmeyen vektor boyutu -> " << feat.size() << endl;
            return false;
        }

        for (float v : feat) {
            if (!isfinite(v)) ++outNonFiniteCount;
        }

        allRows.push_back(std::move(feat));
        allLabels.push_back(static_cast<int32_t>(it->second));
    }

    int numSamples = static_cast<int>(allRows.size());
    outFeatures = Mat(numSamples, TOTAL_DIM, CV_32F);
    outLabels   = Mat(numSamples, 1, CV_32S);

    for (int r = 0; r < numSamples; ++r) {
        memcpy(outFeatures.ptr<float>(r), allRows[r].data(),
               static_cast<size_t>(TOTAL_DIM) * sizeof(float));
        outLabels.at<int32_t>(r, 0) = allLabels[r];
    }
    return true;
}

bool saveMatrixBinary(const fs::path& path, const Mat& mat) {
    Mat cont = mat.isContinuous() ? mat : mat.clone();
    ofstream out(path, ios::binary);
    if (!out.is_open()) return false;

    int32_t rows = cont.rows;
    int32_t cols = cont.cols;
    int32_t type = cont.type();

    out.write(reinterpret_cast<const char*>(&rows), sizeof(int32_t));
    out.write(reinterpret_cast<const char*>(&cols), sizeof(int32_t));
    out.write(reinterpret_cast<const char*>(&type), sizeof(int32_t));

    size_t totalBytes = static_cast<size_t>(cont.total()) * cont.elemSize();
    out.write(reinterpret_cast<const char*>(cont.data), static_cast<streamsize>(totalBytes));
    return out.good();
}

void saveFeatureVisualization(const ManifestEntry& sampleEntry,
                              const fs::path& outPath) {
    Mat raw = imread(sampleEntry.fullPath.string(), IMREAD_COLOR);
    if (raw.empty()) return;

    Mat roi = resizeToFixed(raw);
    Mat gray, lbpMap, hogMag;
    FeatureNorms norms;
    vector<float> feat = extractCombinedFeature(roi, &norms, &gray, &lbpMap, &hogMag);

    Mat dispRoi, dispGray, dispLbp, dispHog, grayBgr, lbpBgr, hogColor;
    cvtColor(gray, grayBgr, COLOR_GRAY2BGR);
    cvtColor(lbpMap, lbpBgr, COLOR_GRAY2BGR);
    applyColorMap(hogMag, hogColor, COLORMAP_INFERNO);

    resize(roi,      dispRoi,  Size(180, 180), 0, 0, INTER_NEAREST);
    resize(grayBgr,  dispGray, Size(180, 180), 0, 0, INTER_NEAREST);
    resize(lbpBgr,   dispLbp,  Size(180, 180), 0, 0, INTER_NEAREST);
    resize(hogColor, dispHog,  Size(180, 180), 0, 0, INTER_NEAREST);

    Mat canvas(545, 980, CV_8UC3, Scalar(24, 24, 28));

    putText(canvas,
            format("Ornek: %s/%s | ROI=128x128 | Vektor=%d (CV_32F)",
                   sampleEntry.className.c_str(), sampleEntry.filename.c_str(), TOTAL_DIM),
            Point(24, 34), FONT_HERSHEY_SIMPLEX, 0.60, Scalar(240, 240, 240), 1, LINE_AA);

    const int yImg = 62;
    const int xs[4] = {85, 295, 505, 715};
    const char* titles[4] = {
        "1. ROI (128x128)",
        "2. Gri Seviye",
        "3. LBP Haritasi",
        "4. HoG Gradyan"
    };
    const Mat* tiles[4] = {&dispRoi, &dispGray, &dispLbp, &dispHog};

    for (int i = 0; i < 4; ++i) {
        tiles[i]->copyTo(canvas(Rect(xs[i], yImg, 180, 180)));
        rectangle(canvas, Rect(xs[i], yImg, 180, 180), Scalar(95, 95, 110), 1);
        putText(canvas, titles[i], Point(xs[i], yImg + 202),
                FONT_HERSHEY_SIMPLEX, 0.48, Scalar(220, 220, 220), 1, LINE_AA);
    }

    // Birleşik öznitelik vektörü grafiği
    const int plotX = 60;
    const int plotY = 315;
    const int plotW = 860;
    const int plotH = 175;

    putText(canvas, "Color Hist [0..95]",    Point(plotX,       plotY - 12), FONT_HERSHEY_SIMPLEX, 0.45, Scalar(0, 180, 255), 1, LINE_AA);
    putText(canvas, "LBP [96..351]",         Point(plotX + 190, plotY - 12), FONT_HERSHEY_SIMPLEX, 0.45, Scalar(80, 220, 100), 1, LINE_AA);
    putText(canvas, "HoG [352..2115]",       Point(plotX + 340, plotY - 12), FONT_HERSHEY_SIMPLEX, 0.45, Scalar(255, 190, 60), 1, LINE_AA);
    putText(canvas, format("L2 Norm (Birlesik) = %.4f", norms.combined),
            Point(plotX + 640, plotY - 12), FONT_HERSHEY_SIMPLEX, 0.45, Scalar(200, 200, 200), 1, LINE_AA);

    rectangle(canvas, Rect(plotX, plotY, plotW, plotH), Scalar(36, 36, 44), FILLED);
    rectangle(canvas, Rect(plotX, plotY, plotW, plotH), Scalar(100, 100, 115), 1);

    float maxVal = 0.0f;
    for (float v : feat) {
        if (v > maxVal) maxVal = v;
    }
    if (maxVal < 1e-6f) maxVal = 1.0f;

    int xColorEnd = plotX + static_cast<int>(lround((static_cast<double>(COLOR_DIM) / (TOTAL_DIM - 1)) * (plotW - 1)));
    int xLbpEnd   = plotX + static_cast<int>(lround((static_cast<double>(COLOR_DIM + LBP_DIM) / (TOTAL_DIM - 1)) * (plotW - 1)));

    for (int i = 0; i < TOTAL_DIM; ++i) {
        int x = plotX + static_cast<int>(lround((static_cast<double>(i) / (TOTAL_DIM - 1)) * (plotW - 1)));
        int h = static_cast<int>(lround((feat[i] / maxVal) * (plotH - 12)));
        int yTop = max(plotY + 2, plotY + plotH - 1 - h);

        Scalar col = (i < COLOR_DIM) ? Scalar(0, 180, 255)
                   : (i < COLOR_DIM + LBP_DIM) ? Scalar(80, 220, 100)
                                               : Scalar(255, 190, 60);
        line(canvas, Point(x, plotY + plotH - 1), Point(x, yTop), col, 1);
    }

    line(canvas, Point(xColorEnd, plotY), Point(xColorEnd, plotY + plotH), Scalar(180, 180, 195), 1);
    line(canvas, Point(xLbpEnd, plotY),   Point(xLbpEnd, plotY + plotH),   Scalar(180, 180, 195), 1);

    putText(canvas, format("%.3f", maxVal), Point(10, plotY + 14),
            FONT_HERSHEY_SIMPLEX, 0.38, Scalar(180, 180, 180), 1, LINE_AA);
    putText(canvas, "0", Point(plotX, plotY + plotH + 20),
            FONT_HERSHEY_SIMPLEX, 0.40, Scalar(180, 180, 180), 1, LINE_AA);
    putText(canvas, "96", Point(xColorEnd - 8, plotY + plotH + 20),
            FONT_HERSHEY_SIMPLEX, 0.40, Scalar(180, 180, 180), 1, LINE_AA);
    putText(canvas, "352", Point(xLbpEnd - 12, plotY + plotH + 20),
            FONT_HERSHEY_SIMPLEX, 0.40, Scalar(180, 180, 180), 1, LINE_AA);
    putText(canvas, "2115", Point(plotX + plotW - 28, plotY + plotH + 20),
            FONT_HERSHEY_SIMPLEX, 0.40, Scalar(180, 180, 180), 1, LINE_AA);

    imwrite(outPath.string(), canvas);
}

int main() {
    const vector<string> classes = {"airplanes", "Motorbikes", "watch", "bonsai", "butterfly"};
    map<string, int> classToId;
    for (size_t i = 0; i < classes.size(); ++i) {
        classToId[classes[i]] = static_cast<int>(i);
    }

    const fs::path prevDir("../Proje_14.1");
    const fs::path trainManifestPath = prevDir / "manifests" / "train_manifest.csv";
    const fs::path testManifestPath  = prevDir / "manifests" / "test_manifest.csv";
    const fs::path featuresDir("features");
    const fs::path outputDir("output_images");

    if (!fs::exists(trainManifestPath) || !fs::exists(testManifestPath)) {
        cerr << "HATA: Proje_14.1 manifest dosyalari bulunamadi! Once Proje_14.1 calistirilmalidir." << endl;
        return -1;
    }

    fs::create_directories(featuresDir);
    fs::create_directories(outputDir);

    vector<ManifestEntry> trainEntries = readManifest(trainManifestPath, prevDir);
    vector<ManifestEntry> testEntries  = readManifest(testManifestPath, prevDir);
    if (trainEntries.empty() || testEntries.empty()) {
        cerr << "HATA: Manifest dosyalari bos veya okunamadi!" << endl;
        return -1;
    }

    // Veri sızıntısı kontrolü
    set<string> trainKeys, testKeys;
    for (const auto& e : trainEntries) trainKeys.insert(e.className + "/" + e.filename);
    for (const auto& e : testEntries)  testKeys.insert(e.className + "/" + e.filename);
    int leakageCount = 0;
    for (const auto& k : trainKeys) {
        if (testKeys.count(k) > 0) ++leakageCount;
    }

    Mat X_train, y_train, X_test, y_test;
    int nonFiniteTrain = 0, nonFiniteTest = 0;

    if (!buildFeatureDataset(trainEntries, classToId, X_train, y_train, nonFiniteTrain) ||
        !buildFeatureDataset(testEntries,  classToId, X_test,  y_test,  nonFiniteTest)) {
        return -1;
    }

    // Etiket eşleme tablosunu kaydet
    ofstream labelCsv(featuresDir / "label_map.csv");
    labelCsv << "label_id,class_name\n";
    for (size_t i = 0; i < classes.size(); ++i) {
        labelCsv << i << "," << classes[i] << "\n";
    }
    labelCsv.close();

    // Matrisleri ikili (.bin) formatta kaydet (Görev 14.3'te doğrudan yüklenecek)
    bool savedOk = saveMatrixBinary(featuresDir / "X_train.bin", X_train) &&
                   saveMatrixBinary(featuresDir / "y_train.bin", y_train) &&
                   saveMatrixBinary(featuresDir / "X_test.bin",  X_test)  &&
                   saveMatrixBinary(featuresDir / "y_test.bin",  y_test);
    if (!savedOk) {
        cerr << "HATA: Oznitelik matrisleri diske kaydedilemedi!" << endl;
        return -1;
    }

    // İlk eğitim görüntüsünde alt-vektör norm doğrulaması ve görselleştirme
    Mat sampleRoi = resizeToFixed(imread(trainEntries[0].fullPath.string(), IMREAD_COLOR));
    FeatureNorms sampleNorms;
    extractCombinedFeature(sampleRoi, &sampleNorms);
    fs::path visPath = outputDir / "1_oznitelik_cikarimi_ornek.jpg";
    saveFeatureVisualization(trainEntries[0], visPath);

    // Sınıf bazında etiket dağılımını say
    vector<int> trainCounts(classes.size(), 0), testCounts(classes.size(), 0);
    for (int r = 0; r < y_train.rows; ++r) ++trainCounts[y_train.at<int32_t>(r, 0)];
    for (int r = 0; r < y_test.rows;  ++r) ++testCounts[y_test.at<int32_t>(r, 0)];

    ofstream reportTxt(featuresDir / "feature_raporu.txt");
    auto logLine = [&](const string& s) {
        cout << s << '\n';
        if (reportTxt.is_open()) reportTxt << s << '\n';
    };

    logLine("=================================================================================");
    logLine("HAFTA 14 - GOREV 2: ROI (128x128) -> RENK HIST + LBP + HoG OZNITELIK MATRISLERI");
    logLine("=================================================================================");
    logLine("Alt Oznitelik Yerlesimi : [0..95] Renk Hist (96) | [96..351] LBP (256) | [352..2115] HoG (1764)");
    logLine("Toplam Vektor Boyutu    : " + to_string(TOTAL_DIM));
    logLine("---------------------------------------------------------------------------------");
    char matBuf[256];
    snprintf(matBuf, sizeof(matBuf), "X_train : %4d x %4d | tip = %s | non-finite = %d",
             X_train.rows, X_train.cols, (X_train.type() == CV_32F ? "CV_32F" : "DIGER"), nonFiniteTrain);
    logLine(matBuf);
    snprintf(matBuf, sizeof(matBuf), "y_train : %4d x %4d | tip = %s",
             y_train.rows, y_train.cols, (y_train.type() == CV_32S ? "CV_32S" : "DIGER"));
    logLine(matBuf);
    snprintf(matBuf, sizeof(matBuf), "X_test  : %4d x %4d | tip = %s | non-finite = %d",
             X_test.rows, X_test.cols, (X_test.type() == CV_32F ? "CV_32F" : "DIGER"), nonFiniteTest);
    logLine(matBuf);
    snprintf(matBuf, sizeof(matBuf), "y_test  : %4d x %4d | tip = %s",
             y_test.rows, y_test.cols, (y_test.type() == CV_32S ? "CV_32S" : "DIGER"));
    logLine(matBuf);
    logLine("---------------------------------------------------------------------------------");
    snprintf(matBuf, sizeof(matBuf),
             "Ornek Norm Kontrolu     : Color=%.4f | LBP=%.4f | HoG=%.4f | Birlesik=%.4f",
             sampleNorms.color, sampleNorms.lbp, sampleNorms.hog, sampleNorms.combined);
    logLine(matBuf);
    logLine("Veri Sizintisi (n)      : " + to_string(leakageCount) + " ortak dosya");
    logLine("---------------------------------------------------------------------------------");
    logLine("Label ID | Sinif        | Train Sayisi | Test Sayisi");
    for (size_t i = 0; i < classes.size(); ++i) {
        snprintf(matBuf, sizeof(matBuf), "%8zu | %-12s | %12d | %11d",
                 i, classes[i].c_str(), trainCounts[i], testCounts[i]);
        logLine(matBuf);
    }
    logLine("---------------------------------------------------------------------------------");
    ostringstream oss;
    oss << fixed << setprecision(4) << "X_train[0] ilk degerler -> Color: ";
    for (int i = 0; i < 4; ++i) oss << X_train.at<float>(0, i) << " ";
    oss << "| LBP: ";
    for (int i = COLOR_DIM; i < COLOR_DIM + 4; ++i) oss << X_train.at<float>(0, i) << " ";
    oss << "| HoG: ";
    for (int i = COLOR_DIM + LBP_DIM; i < COLOR_DIM + LBP_DIM + 4; ++i) oss << X_train.at<float>(0, i) << " ";
    logLine(oss.str());
    logLine("Kaydedilen dosyalar     : features/X_train.bin, y_train.bin, X_test.bin, y_test.bin");
    logLine("                          features/label_map.csv, features/feature_raporu.txt");
    logLine("Gorsel dogrulama        : " + visPath.generic_string());
    logLine("=================================================================================");

    return (leakageCount == 0 && nonFiniteTrain == 0 && nonFiniteTest == 0) ? 0 : 1;
}