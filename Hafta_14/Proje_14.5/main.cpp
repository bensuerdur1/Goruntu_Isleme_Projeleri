#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <opencv2/opencv.hpp>
#include <opencv2/ml.hpp>

namespace fs = std::filesystem;
using namespace std;
using namespace cv;

// Proje 14.2 oznitelik yerlesimi
constexpr int COLOR_START = 0;
constexpr int COLOR_DIM   = 96;   // [0..95]
constexpr int LBP_START   = 96;
constexpr int LBP_DIM     = 256;  // [96..351]
constexpr int HOG_START   = 352;
constexpr int HOG_DIM     = 1764; // [352..2115]
constexpr int TOTAL_DIM   = COLOR_DIM + LBP_DIM + HOG_DIM; // 2116

enum class ModelKind {
    CUSTOM_KNN,
    OPENCV_KNN,
    SVM_LINEAR,
    SVM_RBF,
    RTREES
};

struct ManifestEntry {
    string split;
    string className;
    string filename;
    fs::path fullPath;
};

struct ModelResult {
    string name;
    ModelKind kind = ModelKind::CUSTOM_KNN;
    int k = 1;
    int correct = 0;
    double accuracy = 0.0;
    vector<int> preds;
    vector<vector<int>> cm;
};

struct AblationRow {
    string featureName;
    int dim = 0;
    string params;
    int correct = 0;
    double accuracy = 0.0;
    vector<int> preds;
};

// =========================================================================
// 1. DOSYA OKUYUCULAR
// =========================================================================
bool loadMatrixBinary(const fs::path& path, Mat& mat) {
    ifstream in(path, ios::binary);
    if (!in.is_open()) return false;

    int32_t rows = 0, cols = 0, type = 0;
    in.read(reinterpret_cast<char*>(&rows), sizeof(int32_t));
    in.read(reinterpret_cast<char*>(&cols), sizeof(int32_t));
    in.read(reinterpret_cast<char*>(&type), sizeof(int32_t));
    if (!in.good() || rows <= 0 || cols <= 0) return false;

    mat.create(rows, cols, type);
    size_t totalBytes = static_cast<size_t>(mat.total()) * mat.elemSize();
    in.read(reinterpret_cast<char*>(mat.data), static_cast<streamsize>(totalBytes));
    return in.good();
}

vector<string> loadLabelMap(const fs::path& csvPath) {
    map<int, string> idToName;
    ifstream in(csvPath);
    if (!in.is_open()) return {};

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
        string idStr, name;
        if (!getline(ss, idStr, ',') || !getline(ss, name)) continue;
        idToName[stoi(idStr)] = name;
    }

    vector<string> names;
    for (int id = 0; id < static_cast<int>(idToName.size()); ++id) {
        if (idToName.count(id) == 0) return {};
        names.push_back(idToName[id]);
    }
    return names;
}

vector<ManifestEntry> readManifest(const fs::path& csvPath, const fs::path& baseDir) {
    vector<ManifestEntry> entries;
    ifstream in(csvPath);
    if (!in.is_open()) return entries;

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

vector<int> matLabelsToVector(const Mat& labels) {
    Mat cont = labels.isContinuous() ? labels : labels.clone();
    vector<int> out(cont.rows);
    for (int r = 0; r < cont.rows; ++r) {
        out[r] = static_cast<int>(cont.at<int32_t>(r, 0));
    }
    return out;
}

vector<int> floatPredsToVector(const Mat& preds) {
    Mat cont = preds.isContinuous() ? preds : preds.clone();
    vector<int> out(cont.rows);
    for (int r = 0; r < cont.rows; ++r) {
        out[r] = static_cast<int>(lround(cont.at<float>(r, 0)));
    }
    return out;
}

vector<vector<float>> matToVectors(const Mat& mat) {
    Mat cont = mat.isContinuous() ? mat : mat.clone();
    vector<vector<float>> rows(cont.rows, vector<float>(cont.cols));
    for (int r = 0; r < cont.rows; ++r) {
        memcpy(rows[r].data(), cont.ptr<float>(r),
               static_cast<size_t>(cont.cols) * sizeof(float));
    }
    return rows;
}

// =========================================================================
// 2. OZEL k-NN (HAFTA 13 OKLID UZAKLIGI) VE ALT OZNITELIK DILIMLEME
// =========================================================================
double euclideanDistance(const vector<float>& v1, const vector<float>& v2) {
    double sumSq = 0.0;
    for (size_t i = 0; i < v1.size(); ++i) {
        double diff = static_cast<double>(v1[i]) - static_cast<double>(v2[i]);
        sumSq += diff * diff;
    }
    return sqrt(sumSq);
}

vector<int> predictCustomKNN(const Mat& X_train,
                             const vector<int>& trainLabels,
                             const Mat& X_test,
                             int k,
                             int numClasses) {
    vector<vector<float>> trainVecs = matToVectors(X_train);
    vector<vector<float>> testVecs  = matToVectors(X_test);
    const int nTrain = static_cast<int>(trainVecs.size());
    const int nTest  = static_cast<int>(testVecs.size());
    const int kEff   = max(1, min(k, nTrain));

    vector<int> preds(nTest, 0);
    vector<pair<double, int>> distIdx(nTrain);

    for (int i = 0; i < nTest; ++i) {
        for (int j = 0; j < nTrain; ++j) {
            distIdx[j] = {euclideanDistance(testVecs[i], trainVecs[j]), j};
        }

        partial_sort(distIdx.begin(), distIdx.begin() + kEff, distIdx.end(),
                     [](const pair<double, int>& a, const pair<double, int>& b) {
                         if (a.first != b.first) return a.first < b.first;
                         return a.second < b.second;
                     });

        vector<int> votes(numClasses, 0);
        vector<double> closestDist(numClasses, numeric_limits<double>::max());

        for (int t = 0; t < kEff; ++t) {
            double d = distIdx[t].first;
            int lbl = trainLabels[distIdx[t].second];
            if (lbl >= 0 && lbl < numClasses) {
                ++votes[lbl];
                if (d < closestDist[lbl]) closestDist[lbl] = d;
            }
        }

        int bestLabel = 0;
        int bestVotes = -1;
        double bestMinDist = numeric_limits<double>::max();
        for (int c = 0; c < numClasses; ++c) {
            if (votes[c] > bestVotes ||
                (votes[c] == bestVotes && closestDist[c] < bestMinDist)) {
                bestVotes = votes[c];
                bestMinDist = closestDist[c];
                bestLabel = c;
            }
        }
        preds[i] = bestLabel;
    }
    return preds;
}

// Secilen sutun araligini kopyalar ve her satiri birim L2 normuna olcekler
Mat sliceAndL2Normalize(const Mat& src, int startCol, int numCols) {
    Mat sub = src(Rect(startCol, 0, numCols, src.rows)).clone();
    for (int r = 0; r < sub.rows; ++r) {
        float* ptr = sub.ptr<float>(r);
        double sumSq = 0.0;
        for (int c = 0; c < sub.cols; ++c) {
            double v = static_cast<double>(ptr[c]);
            sumSq += v * v;
        }
        double norm = sqrt(sumSq);
        if (norm > 1e-12) {
            float inv = static_cast<float>(1.0 / norm);
            for (int c = 0; c < sub.cols; ++c) {
                ptr[c] *= inv;
            }
        }
    }
    return sub;
}

// =========================================================================
// 3. DEGERLENDIRME VE METIN FORMATLAMA
// =========================================================================
int countCorrect(const vector<int>& yTrue, const vector<int>& yPred) {
    int ok = 0;
    for (size_t i = 0; i < yTrue.size(); ++i) {
        if (yTrue[i] == yPred[i]) ++ok;
    }
    return ok;
}

vector<vector<int>> buildConfusionMatrix(const vector<int>& yTrue,
                                         const vector<int>& yPred,
                                         int numClasses) {
    vector<vector<int>> cm(numClasses, vector<int>(numClasses, 0));
    for (size_t i = 0; i < yTrue.size(); ++i) {
        if (yTrue[i] >= 0 && yTrue[i] < numClasses &&
            yPred[i] >= 0 && yPred[i] < numClasses) {
            ++cm[yTrue[i]][yPred[i]];
        }
    }
    return cm;
}

string formatConfusionMatrixText(const string& title,
                                 const vector<vector<int>>& cm,
                                 const vector<string>& classNames) {
    ostringstream oss;
    oss << title << "\n";
    oss << left << setw(13) << "Gercek\\Tahmin";
    for (const auto& name : classNames) {
        string shortName = (name.size() > 9) ? name.substr(0, 9) : name;
        oss << " | " << right << setw(9) << shortName;
    }
    oss << " | Dogruluk\n";
    oss << string(13 + classNames.size() * 12 + 11, '-') << "\n";

    for (size_t r = 0; r < classNames.size(); ++r) {
        int rowSum = 0;
        for (size_t c = 0; c < classNames.size(); ++c) rowSum += cm[r][c];
        double rowAcc = (rowSum > 0) ? (100.0 * cm[r][r] / rowSum) : 0.0;

        oss << left << setw(13) << classNames[r];
        for (size_t c = 0; c < classNames.size(); ++c) {
            oss << " | " << right << setw(9) << cm[r][c];
        }
        oss << " | " << fixed << setprecision(1) << setw(6) << rowAcc << "%\n";
    }
    return oss.str();
}

// =========================================================================
// 4. EN IYI MODELI SECILEN OZNITELIK KUMESIYLE SIFIRDAN EGITME
// =========================================================================
AblationRow trainAndEvalFeatureSubset(const ModelResult& bestModel,
                                      const string& subsetName,
                                      int startCol,
                                      int dim,
                                      const Mat& X_trainFull,
                                      const Mat& y_train,
                                      const vector<int>& trainLabels,
                                      const Mat& X_testFull,
                                      const vector<int>& testLabels,
                                      int numClasses) {
    Mat X_tr = sliceAndL2Normalize(X_trainFull, startCol, dim);
    Mat X_te = sliceAndL2Normalize(X_testFull,  startCol, dim);

    AblationRow row;
    row.featureName = subsetName;
    row.dim = dim;

    if (bestModel.kind == ModelKind::CUSTOM_KNN) {
        row.preds = predictCustomKNN(X_tr, trainLabels, X_te, bestModel.k, numClasses);
        row.params = cv::format("k=%d (Oklid)", bestModel.k);
    } else if (bestModel.kind == ModelKind::OPENCV_KNN) {
        Ptr<ml::KNearest> knn = ml::KNearest::create();
        knn->setAlgorithmType(ml::KNearest::BRUTE_FORCE);
        knn->setIsClassifier(true);
        knn->train(X_tr, ml::ROW_SAMPLE, y_train);
        Mat preds;
        knn->findNearest(X_te, bestModel.k, preds);
        row.preds = floatPredsToVector(preds);
        row.params = cv::format("k=%d (BRUTE_FORCE)", bestModel.k);
    } else if (bestModel.kind == ModelKind::SVM_LINEAR) {
        Ptr<ml::TrainData> td = ml::TrainData::create(X_tr, ml::ROW_SAMPLE, y_train);
        Ptr<ml::SVM> svm = ml::SVM::create();
        svm->setType(ml::SVM::C_SVC);
        svm->setKernel(ml::SVM::LINEAR);
        svm->setTermCriteria(TermCriteria(TermCriteria::MAX_ITER + TermCriteria::EPS, 1000, 1e-5));
        ml::ParamGrid cGrid(0.1, 320.0, 5.0);
        svm->trainAuto(td, 5, cGrid);
        Mat preds;
        svm->predict(X_te, preds);
        row.preds = floatPredsToVector(preds);
        row.params = cv::format("C=%.3f", svm->getC());
    } else if (bestModel.kind == ModelKind::SVM_RBF) {
        Ptr<ml::TrainData> td = ml::TrainData::create(X_tr, ml::ROW_SAMPLE, y_train);
        Ptr<ml::SVM> svm = ml::SVM::create();
        svm->setType(ml::SVM::C_SVC);
        svm->setKernel(ml::SVM::RBF);
        svm->setTermCriteria(TermCriteria(TermCriteria::MAX_ITER + TermCriteria::EPS, 1000, 1e-5));
        ml::ParamGrid cGrid(0.1, 320.0, 5.0);
        ml::ParamGrid gGrid(0.01, 10.0, 3.2);
        svm->trainAuto(td, 5, cGrid, gGrid);
        Mat preds;
        svm->predict(X_te, preds);
        row.preds = floatPredsToVector(preds);
        row.params = cv::format("C=%.3f, g=%.3f", svm->getC(), svm->getGamma());
    } else {
        cv::setRNGSeed(42);
        Ptr<ml::TrainData> td = ml::TrainData::create(X_tr, ml::ROW_SAMPLE, y_train);
        Ptr<ml::RTrees> rt = ml::RTrees::create();
        rt->setMaxDepth(15);
        rt->setMinSampleCount(4);
        rt->setRegressionAccuracy(0.0f);
        rt->setUseSurrogates(false);
        rt->setMaxCategories(numClasses);
        rt->setActiveVarCount(0); // otomatik sqrt(dim)
        rt->setTermCriteria(TermCriteria(TermCriteria::MAX_ITER, 200, 0.0));
        rt->train(td);
        Mat preds;
        rt->predict(X_te, preds);
        row.preds = floatPredsToVector(preds);
        row.params = cv::format("%zu agac", rt->getRoots().size());
    }

    row.correct = countCorrect(testLabels, row.preds);
    row.accuracy = 100.0 * row.correct / static_cast<double>(testLabels.size());
    return row;
}

// =========================================================================
// 5. YANLIS SINIFLANDIRILAN EN AZ 5 RESMI GORSELLESTIRME
// =========================================================================
vector<int> pickMisclassifiedIndices(const vector<int>& yTrue,
                                     const vector<int>& yPred,
                                     int maxShow = 6) {
    vector<int> allWrong;
    for (int i = 0; i < static_cast<int>(yTrue.size()); ++i) {
        if (yTrue[i] != yPred[i]) allWrong.push_back(i);
    }

    vector<int> selected;
    set<int> usedTrueClasses;
    set<int> usedIdx;

    // 1. tur: her gercek siniftan en fazla 1 ornek (cesitlilik icin)
    for (int idx : allWrong) {
        if (static_cast<int>(selected.size()) >= maxShow) break;
        if (usedTrueClasses.count(yTrue[idx]) == 0) {
            selected.push_back(idx);
            usedTrueClasses.insert(yTrue[idx]);
            usedIdx.insert(idx);
        }
    }

    // 2. tur: 6'ya tamamla
    for (int idx : allWrong) {
        if (static_cast<int>(selected.size()) >= maxShow) break;
        if (usedIdx.count(idx) == 0) {
            selected.push_back(idx);
            usedIdx.insert(idx);
        }
    }
    return selected;
}

void saveMisclassifiedCollage(const vector<int>& chosenIndices,
                              const vector<ManifestEntry>& testEntries,
                              const vector<int>& testLabels,
                              const vector<int>& preds,
                              const vector<string>& classNames,
                              const string& modelName,
                              const fs::path& outPath) {
    if (chosenIndices.empty()) return;

    const int nShow = static_cast<int>(chosenIndices.size());
    const int cols = min(3, nShow);
    const int rows = (nShow + cols - 1) / cols;

    const int pad = 18;
    const int headerH = 56;
    const int imgW = 320;
    const int imgH = 240;
    const int textH = 82;
    const int tileW = imgW + 20;
    const int tileH = imgH + textH + 16;

    const int canvasW = pad + cols * (tileW + pad);
    const int canvasH = headerH + rows * (tileH + pad) + pad;
    Mat canvas(canvasH, canvasW, CV_8UC3, Scalar(24, 24, 28));

    putText(canvas,
            cv::format("Yanlis Siniflandirilan Ornekler (%s - Ilk %d Hata)",
                       modelName.c_str(), nShow),
            Point(pad, 36), FONT_HERSHEY_SIMPLEX, 0.62, Scalar(240, 240, 240), 1, LINE_AA);

    for (int i = 0; i < nShow; ++i) {
        int testIdx = chosenIndices[i];
        int r = i / cols;
        int c = i % cols;
        int tx = pad + c * (tileW + pad);
        int ty = headerH + r * (tileH + pad);

        rectangle(canvas, Rect(tx, ty, tileW, tileH), Scalar(36, 36, 44), FILLED);
        rectangle(canvas, Rect(tx, ty, tileW, tileH), Scalar(95, 95, 110), 1);

        int boxX = tx + 10;
        int boxY = ty + 10;
        rectangle(canvas, Rect(boxX, boxY, imgW, imgH), Scalar(18, 18, 22), FILLED);

        Mat raw = imread(testEntries[testIdx].fullPath.string(), IMREAD_COLOR);
        if (!raw.empty()) {
            double scale = min(static_cast<double>(imgW) / raw.cols,
                               static_cast<double>(imgH) / raw.rows);
            int nw = max(1, static_cast<int>(lround(raw.cols * scale)));
            int nh = max(1, static_cast<int>(lround(raw.rows * scale)));
            Mat resized;
            resize(raw, resized, Size(nw, nh), 0, 0, (scale < 1.0) ? INTER_AREA : INTER_LINEAR);
            int ox = boxX + (imgW - nw) / 2;
            int oy = boxY + (imgH - nh) / 2;
            resized.copyTo(canvas(Rect(ox, oy, nw, nh)));
        } else {
            putText(canvas, "Resim okunamadi", Point(boxX + 80, boxY + imgH / 2),
                    FONT_HERSHEY_SIMPLEX, 0.52, Scalar(100, 100, 220), 1, LINE_AA);
        }

        string fname = testEntries[testIdx].filename;
        if (fname.size() > 22) fname = fname.substr(0, 19) + "...";

        int textY = boxY + imgH + 22;
        putText(canvas,
                cv::format("#%d [Test %d] %s", i + 1, testIdx, fname.c_str()),
                Point(tx + 12, textY),
                FONT_HERSHEY_SIMPLEX, 0.45, Scalar(230, 230, 230), 1, LINE_AA);
        putText(canvas,
                cv::format("Gercek : %s", classNames[testLabels[testIdx]].c_str()),
                Point(tx + 12, textY + 24),
                FONT_HERSHEY_SIMPLEX, 0.47, Scalar(90, 225, 110), 1, LINE_AA);
        putText(canvas,
                cv::format("Tahmin : %s", classNames[preds[testIdx]].c_str()),
                Point(tx + 12, textY + 48),
                FONT_HERSHEY_SIMPLEX, 0.47, Scalar(90, 130, 255), 1, LINE_AA);
    }

    imwrite(outPath.string(), canvas);
}

// =========================================================================
// 6. ANA PROGRAM
// =========================================================================
int main() {
    const fs::path dir14_1("../Proje_14.1");
    const fs::path featDir("../Proje_14.2/features");
    const fs::path modelsDir("../Proje_14.4/models");
    const fs::path resultsDir("results");
    const fs::path outputDir("output_images");

    fs::create_directories(resultsDir);
    fs::create_directories(outputDir);

    // 1) Veri ve manifestleri yukle
    Mat X_train, y_train, X_test, y_test;
    if (!loadMatrixBinary(featDir / "X_train.bin", X_train) ||
        !loadMatrixBinary(featDir / "y_train.bin", y_train) ||
        !loadMatrixBinary(featDir / "X_test.bin",  X_test)  ||
        !loadMatrixBinary(featDir / "y_test.bin",  y_test)) {
        cerr << "HATA: Proje_14.2/features/*.bin dosyalari yuklenemedi!" << endl;
        return -1;
    }

    vector<string> classNames = loadLabelMap(featDir / "label_map.csv");
    vector<ManifestEntry> testEntries = readManifest(dir14_1 / "manifests/test_manifest.csv", dir14_1);
    if (classNames.empty() || static_cast<int>(testEntries.size()) != X_test.rows) {
        cerr << "HATA: label_map.csv veya test_manifest.csv X_test ile eslesmiyor!" << endl;
        return -1;
    }

    const int nTest = X_test.rows;
    const int numClasses = static_cast<int>(classNames.size());
    vector<int> trainLabels = matLabelsToVector(y_train);
    vector<int> testLabels  = matLabelsToVector(y_test);

    // 2) Proje 14.4'te kaydedilen modelleri yukle
    const fs::path linPath = modelsDir / "svm_linear.yml";
    const fs::path rbfPath = modelsDir / "svm_rbf.yml";
    const fs::path rtPath  = modelsDir / "rtrees.yml";

    Ptr<ml::SVM> svmLinear = ml::SVM::load(linPath.string());
    Ptr<ml::SVM> svmRbf    = ml::SVM::load(rbfPath.string());
    Ptr<ml::RTrees> rtrees = ml::RTrees::load(rtPath.string());

    if (svmLinear.empty() || !svmLinear->isTrained() ||
        svmRbf.empty()    || !svmRbf->isTrained() ||
        rtrees.empty()    || !rtrees->isTrained()) {
        cerr << "HATA: Proje_14.4/models/*.yml dosyalari bulunamadi veya okunamadi! Once Proje_14.4 calistirilmalidir." << endl;
        return -1;
    }

    // OpenCV KNearest (yalnizca X_train / y_train ile)
    Ptr<ml::KNearest> cvKnn = ml::KNearest::create();
    cvKnn->setAlgorithmType(ml::KNearest::BRUTE_FORCE);
    cvKnn->setIsClassifier(true);
    cvKnn->train(X_train, ml::ROW_SAMPLE, y_train);

    // 3) Tum modellerin test degerlendirmesi
    vector<ModelResult> allModels;

    for (int k : {1, 3, 5}) {
        ModelResult m;
        m.name = cv::format("Custom k-NN (k=%d)", k);
        m.kind = ModelKind::CUSTOM_KNN;
        m.k = k;
        m.preds = predictCustomKNN(X_train, trainLabels, X_test, k, numClasses);
        allModels.push_back(std::move(m));
    }

    for (int k : {1, 3, 5}) {
        ModelResult m;
        m.name = cv::format("cv::ml::KNearest (k=%d)", k);
        m.kind = ModelKind::OPENCV_KNN;
        m.k = k;
        Mat preds;
        cvKnn->findNearest(X_test, k, preds);
        m.preds = floatPredsToVector(preds);
        allModels.push_back(std::move(m));
    }

    {
        ModelResult m;
        m.name = "cv::ml::SVM (LINEAR)";
        m.kind = ModelKind::SVM_LINEAR;
        Mat preds;
        svmLinear->predict(X_test, preds);
        m.preds = floatPredsToVector(preds);
        allModels.push_back(std::move(m));
    }
    {
        ModelResult m;
        m.name = "cv::ml::SVM (RBF)";
        m.kind = ModelKind::SVM_RBF;
        Mat preds;
        svmRbf->predict(X_test, preds);
        m.preds = floatPredsToVector(preds);
        allModels.push_back(std::move(m));
    }
    {
        ModelResult m;
        m.name = "cv::ml::RTrees";
        m.kind = ModelKind::RTREES;
        Mat preds;
        rtrees->predict(X_test, preds);
        m.preds = floatPredsToVector(preds);
        allModels.push_back(std::move(m));
    }

    int bestIdx = 0;
    for (size_t i = 0; i < allModels.size(); ++i) {
        allModels[i].correct  = countCorrect(testLabels, allModels[i].preds);
        allModels[i].accuracy = 100.0 * allModels[i].correct / static_cast<double>(nTest);
        allModels[i].cm       = buildConfusionMatrix(testLabels, allModels[i].preds, numClasses);
        if (allModels[i].correct > allModels[bestIdx].correct) {
            bestIdx = static_cast<int>(i);
        }
    }

    ofstream reportTxt(resultsDir / "degerlendirme_raporu.txt");
    auto logLine = [&](const string& s) {
        cout << s << '\n';
        if (reportTxt.is_open()) reportTxt << s << '\n';
    };

    logLine("====================================================================================");
    logLine("HAFTA 14 - GOREV 5.1: TUM MODELLERIN TEST DOGRULUGU VE KARISIKLIK MATRISLERI");
    logLine("====================================================================================");
    logLine(cv::format("Test ornek sayisi: %d | Sinif sayisi: %d", nTest, numClasses));
    logLine("------------------------------------------------------------------------------------");
    logLine("Model                     | Dogru / Toplam | Dogruluk");
    logLine("------------------------------------------------------------------------------------");
    for (size_t i = 0; i < allModels.size(); ++i) {
        const auto& m = allModels[i];
        string mark = (static_cast<int>(i) == bestIdx) ? "  <-- EN IYI MODEL" : "";
        logLine(cv::format("%-25s | %6d / %-5d | %6.2f%%%s",
                           m.name.c_str(), m.correct, nTest, m.accuracy, mark.c_str()));
    }
    logLine("------------------------------------------------------------------------------------");
    for (const auto& m : allModels) {
        logLine(formatConfusionMatrixText(
            cv::format("[%s] Karisiklik Matrisi (%.2f%%)", m.name.c_str(), m.accuracy),
            m.cm, classNames));
    }

    // 4) En iyi modeli 4 farkli oznitelik kumesiyle yeniden egit ve tabloda goster
    const ModelResult& bestModel = allModels[bestIdx];
    cout << "En iyi model (" << bestModel.name
         << ") 4 oznitelik kumesi uzerinde yeniden egitiliyor..." << endl;

    struct SubsetSpec {
        string label;
        int start;
        int dim;
    };
    const vector<SubsetSpec> subsets = {
        {"Yalniz Renk",   COLOR_START, COLOR_DIM},
        {"Yalniz LBP",    LBP_START,   LBP_DIM},
        {"Yalniz HoG",    HOG_START,   HOG_DIM},
        {"Hepsi Birlikte", 0,          TOTAL_DIM}
    };

    vector<AblationRow> ablationRows;
    for (const auto& s : subsets) {
        cout << "  -> " << s.label << " (" << s.dim << " boyut)..." << flush;
        AblationRow row = trainAndEvalFeatureSubset(
            bestModel, s.label, s.start, s.dim,
            X_train, y_train, trainLabels,
            X_test, testLabels, numClasses);
        cout << cv::format(" tamamlandi (%.2f%%)\n", row.accuracy);
        ablationRows.push_back(std::move(row));
    }

    logLine("====================================================================================");
    logLine(cv::format("HAFTA 14 - GOREV 5.2: EN IYI MODEL (%s) OZNITELIK KARSILASTIRMASI",
                       bestModel.name.c_str()));
    logLine("====================================================================================");
    logLine("Oznitelik Kumesi | Boyut | Parametre           | Dogru / Toplam | Dogruluk");
    logLine("------------------------------------------------------------------------------------");
    for (const auto& row : ablationRows) {
        logLine(cv::format("%-16s | %5d | %-19s | %6d / %-5d | %6.2f%%",
                           row.featureName.c_str(), row.dim, row.params.c_str(),
                           row.correct, nTest, row.accuracy));
    }
    logLine("------------------------------------------------------------------------------------");

    // 5) En az 5 yanlis siniflandirilan resmi sec, kaydet ve terminale yaz
    const vector<int>& finalPreds = ablationRows.back().preds;
    int totalWrong = nTest - ablationRows.back().correct;
    vector<int> wrongIndices = pickMisclassifiedIndices(testLabels, finalPreds, 6);

    logLine("====================================================================================");
    logLine(cv::format("HAFTA 14 - GOREV 5.3: YANLIS SINIFLANDIRILAN ORNEKLER (Toplam Hata: %d / %d)",
                       totalWrong, nTest));
    logLine("====================================================================================");

    if (wrongIndices.empty()) {
        logLine("Test kumesinde yanlis siniflandirilan ornek bulunmadi.");
    } else {
        for (size_t i = 0; i < wrongIndices.size(); ++i) {
            int idx = wrongIndices[i];
            logLine(cv::format("  #%zu | Test[%3d] | %-16s | Gercek: %-10s | Tahmin: %-10s | %s",
                               i + 1, idx,
                               testEntries[idx].filename.c_str(),
                               classNames[testLabels[idx]].c_str(),
                               classNames[finalPreds[idx]].c_str(),
                               testEntries[idx].fullPath.generic_string().c_str()));
        }

        fs::path collagePath = outputDir / "yanlis_siniflandirilan_ornekler.jpg";
        saveMisclassifiedCollage(wrongIndices, testEntries, testLabels, finalPreds,
                                 classNames, bestModel.name, collagePath);
        logLine("------------------------------------------------------------------------------------");
        logLine("Gorsel kolaj kaydedildi : " + collagePath.generic_string());
    }

    logLine("Rapor dosyasi kaydedildi: results/degerlendirme_raporu.txt");
    logLine("====================================================================================");
    return 0;
}