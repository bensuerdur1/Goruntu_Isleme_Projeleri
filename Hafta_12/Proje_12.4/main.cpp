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

struct GroundTruthVideo {
    int lineX = 480;
    int expectedTargetCount = 0;
    int expectedOtherCount = 0;
    vector<int> targetCrossingFrames;
};

struct Track {
    int id = 0;
    Point2f prevCenter{0.0f, 0.0f};
    Point2f currCenter{0.0f, 0.0f};
    Rect currBox;
    float currScore = 0.0f;
    bool counted = false;
    int crossedFrame = -1;
    int missedFrames = 0;
};

// *_dogru_cevap.json dosyasından çizgi konumu, hedef sayısı ve geçiş karelerini okur
GroundTruthVideo parseVideoGroundTruth(const string& jsonPath) {
    GroundTruthVideo gt;
    ifstream file(jsonPath);
    if (!file.is_open()) {
        cout << "Uyari: " << jsonPath << " acilamadi!" << endl;
        return gt;
    }

    stringstream buffer;
    buffer << file.rdbuf();
    string text = buffer.str();

    auto extractInt = [&](const string& key, int defVal) -> int {
        size_t pos = text.find(key);
        if (pos == string::npos) return defVal;
        pos += key.size();
        while (pos < text.size() && (text[pos] == ':' || isspace(static_cast<unsigned char>(text[pos])))) pos++;
        size_t endPos = pos;
        while (endPos < text.size() && isdigit(static_cast<unsigned char>(text[endPos]))) endPos++;
        return (endPos > pos) ? stoi(text.substr(pos, endPos - pos)) : defVal;
    };

    gt.lineX = extractInt("\"sayim_cizgisi_x\"", 480);
    gt.expectedTargetCount = extractInt("\"cizgiyi_gecen_hedef_parca\"", 0);
    gt.expectedOtherCount  = extractInt("\"cizgiyi_gecen_diger_parca\"", 0);

    size_t gPos = text.find("\"gecisler\"");
    if (gPos == string::npos) return gt;
    size_t idx = text.find('[', gPos);
    if (idx == string::npos) return gt;

    while (idx < text.size()) {
        if (text[idx] == ']') break;
        if (text[idx] == '{') {
            size_t objEnd = text.find('}', idx);
            if (objEnd == string::npos) break;
            string obj = text.substr(idx, objEnd - idx + 1);

            if (obj.find("\"hedef\"") != string::npos) {
                size_t kPos = obj.find("\"kare\"");
                if (kPos != string::npos) {
                    kPos += 6;
                    while (kPos < obj.size() && !isdigit(static_cast<unsigned char>(obj[kPos]))) kPos++;
                    size_t kEnd = kPos;
                    while (kEnd < obj.size() && isdigit(static_cast<unsigned char>(obj[kEnd]))) kEnd++;
                    if (kEnd > kPos) {
                        gt.targetCrossingFrames.push_back(stoi(obj.substr(kPos, kEnd - kPos)));
                    }
                }
            }
            idx = objEnd + 1;
        } else {
            idx++;
        }
    }
    return gt;
}

void processConveyorVideo(const string& title,
                          const string& videoPath,
                          const string& jsonPath,
                          const string& outVideoPath,
                          const Mat& templ,
                          float scoreThresh = 0.72f,
                          float nmsThresh = 0.30f) {
    VideoCapture cap(videoPath);
    if (!cap.isOpened()) {
        cout << "Hata: " << videoPath << " acilamadi!" << endl;
        return;
    }

    GroundTruthVideo gt = parseVideoGroundTruth(jsonPath);
    int lineX = gt.lineX;

    int frameW = static_cast<int>(cap.get(CAP_PROP_FRAME_WIDTH));
    int frameH = static_cast<int>(cap.get(CAP_PROP_FRAME_HEIGHT));
    double fps = cap.get(CAP_PROP_FPS);
    if (fps <= 0.0) fps = 30.0;
    int totalFrames = static_cast<int>(cap.get(CAP_PROP_FRAME_COUNT));

    VideoWriter writer(outVideoPath, VideoWriter::fourcc('m', 'p', '4', 'v'),
                       fps, Size(frameW, frameH));
    if (!writer.isOpened()) {
        cout << "Hata: " << outVideoPath << " yazilamadi!" << endl;
        return;
    }

    vector<Track> tracks;
    int nextTrackId = 1;
    int countedTargets = 0;
    vector<int> detectedCrossingFrames;
    int flashFrames = 0;

    Mat frame, scoreMap;
    int frameIdx = 0;

    while (cap.read(frame)) {
        // 1. Şablon eşleştirme ve NMSBoxes
        matchTemplate(frame, templ, scoreMap, TM_CCOEFF_NORMED);

        vector<Rect> candBoxes;
        vector<float> candScores;
        for (int r = 0; r < scoreMap.rows; ++r) {
            const float* rowPtr = scoreMap.ptr<float>(r);
            for (int c = 0; c < scoreMap.cols; ++c) {
                if (rowPtr[c] >= scoreThresh) {
                    candBoxes.emplace_back(c, r, templ.cols, templ.rows);
                    candScores.push_back(rowPtr[c]);
                }
            }
        }

        vector<int> keepIdx;
        if (!candBoxes.empty()) {
            dnn::NMSBoxes(candBoxes, candScores, scoreThresh, nmsThresh, keepIdx);
        }

        vector<Rect> detBoxes;
        vector<float> detScores;
        vector<Point2f> detCenters;
        for (int idx : keepIdx) {
            Rect b = candBoxes[idx];
            detBoxes.push_back(b);
            detScores.push_back(candScores[idx]);
            detCenters.emplace_back(b.x + b.width * 0.5f, b.y + b.height * 0.5f);
        }

        // 2. Mevcut izlerle (tracks) tespitleri bant hızına (+6 px/kare) göre eşleştir
        struct PairDist {
            double dist;
            size_t tIdx;
            size_t dIdx;
        };
        vector<PairDist> pairs;
        for (size_t t = 0; t < tracks.size(); ++t) {
            Point2f predictedPos(tracks[t].currCenter.x + 6.0f, tracks[t].currCenter.y);
            for (size_t d = 0; d < detCenters.size(); ++d) {
                double dist = norm(predictedPos - detCenters[d]);
                if (dist <= 32.0 && detCenters[d].x >= tracks[t].currCenter.x - 10.0f) {
                    pairs.push_back({dist, t, d});
                }
            }
        }
        sort(pairs.begin(), pairs.end(), [](const PairDist& a, const PairDist& b) {
            return a.dist < b.dist;
        });

        vector<bool> trackMatched(tracks.size(), false);
        vector<bool> detMatched(detCenters.size(), false);

        for (const auto& p : pairs) {
            if (!trackMatched[p.tIdx] && !detMatched[p.dIdx]) {
                trackMatched[p.tIdx] = true;
                detMatched[p.dIdx] = true;

                Track& tr = tracks[p.tIdx];
                tr.prevCenter = tr.currCenter;
                tr.currCenter = detCenters[p.dIdx];
                tr.currBox    = detBoxes[p.dIdx];
                tr.currScore  = detScores[p.dIdx];
                tr.missedFrames = 0;

                // Soldan sağa x = 480 çizgisini geçiş kontrolü
                if (!tr.counted && tr.prevCenter.x < lineX && tr.currCenter.x >= lineX) {
                    tr.counted = true;
                    tr.crossedFrame = frameIdx;
                    countedTargets++;
                    detectedCrossingFrames.push_back(frameIdx);
                    flashFrames = 6;
                }
            }
        }

        // Eşleşmeyen izleri güncelle ve ekrandan çıkanları temizle
        vector<Track> activeTracks;
        for (size_t t = 0; t < tracks.size(); ++t) {
            if (!trackMatched[t]) {
                tracks[t].missedFrames++;
                tracks[t].prevCenter = tracks[t].currCenter;
                tracks[t].currCenter.x += 6.0f;
            }
            if (tracks[t].missedFrames <= 5 && tracks[t].currCenter.x <= frameW + templ.cols) {
                activeTracks.push_back(tracks[t]);
            }
        }
        tracks = move(activeTracks);

        // Yeni tespitler için yeni iz başlat
        for (size_t d = 0; d < detCenters.size(); ++d) {
            if (!detMatched[d]) {
                Track newTr;
                newTr.id = nextTrackId++;
                newTr.prevCenter = detCenters[d];
                newTr.currCenter = detCenters[d];
                newTr.currBox    = detBoxes[d];
                newTr.currScore  = detScores[d];
                newTr.counted    = (detCenters[d].x >= lineX);
                tracks.push_back(newTr);
            }
        }

        // 3. Görselleştirme ve Video Çıktısı
        Scalar lineColor = (flashFrames > 0) ? Scalar(0, 255, 0) : Scalar(0, 220, 255);
        if (flashFrames > 0) flashFrames--;
        line(frame, Point(lineX, 0), Point(lineX, frameH), lineColor, 3);
        putText(frame, "x = " + to_string(lineX), Point(lineX + 8, frameH - 18),
                FONT_HERSHEY_SIMPLEX, 0.55, lineColor, 2, LINE_AA);

        for (const auto& tr : tracks) {
            if (tr.missedFrames > 0) continue;
            Scalar boxColor = tr.counted ? Scalar(0, 220, 0) : Scalar(0, 140, 255);
            rectangle(frame, tr.currBox, boxColor, 2);
            circle(frame, Point(cvRound(tr.currCenter.x), cvRound(tr.currCenter.y)), 4, boxColor, -1);
            putText(frame, format("#%d (%.2f)", tr.id, tr.currScore),
                    Point(tr.currBox.x, max(18, tr.currBox.y - 6)),
                    FONT_HERSHEY_SIMPLEX, 0.48, boxColor, 2, LINE_AA);
        }

        // Üst bilgi paneli (Sayaç göstergesi)
        rectangle(frame, Point(12, 12), Point(415, 86), Scalar(25, 25, 25), -1);
        rectangle(frame, Point(12, 12), Point(415, 86), Scalar(200, 200, 200), 1);
        putText(frame, "Sayilan Hedef Parca: " + to_string(countedTargets) +
                " / " + to_string(gt.expectedTargetCount),
                Point(24, 44), FONT_HERSHEY_SIMPLEX, 0.72, Scalar(0, 255, 0), 2, LINE_AA);
        putText(frame, "Kare: " + to_string(frameIdx) + " / " + to_string(totalFrames),
                Point(24, 74), FONT_HERSHEY_SIMPLEX, 0.55, Scalar(220, 220, 220), 1, LINE_AA);

        writer.write(frame);
        frameIdx++;
    }

    cap.release();
    writer.release();

    // 4. Konsol Raporu ve JSON Karşılaştırması
    cout << "==========================================================================================" << endl;
    cout << title << " (" << videoPath << ")" << endl;
    cout << "==========================================================================================" << endl;
    cout << "Sayim Cizgisi (x)               : " << lineX << endl;
    cout << "Tespit Edilen Hedef Parca Sayisi: " << countedTargets << endl;
    cout << "JSON Beklenen Hedef Parca Sayisi: " << gt.expectedTargetCount << endl;
    cout << "JSON Diger Parca (Elenen) Sayisi: " << gt.expectedOtherCount << endl;
    cout << "Durum                           : "
         << (countedTargets == gt.expectedTargetCount ? "TAM ESLESME (%100)" : "FARK VAR") << endl;
    cout << "Kaydedilen Cikti Videosu        : " << outVideoPath << endl;
    cout << "------------------------------------------------------------------------------------------" << endl;
    cout << "Gecis Kareleri Karsilastirmasi (Tespit vs JSON):" << endl;

    size_t maxLen = max(detectedCrossingFrames.size(), gt.targetCrossingFrames.size());
    for (size_t i = 0; i < maxLen; ++i) {
        string detStr  = (i < detectedCrossingFrames.size()) ? to_string(detectedCrossingFrames[i]) : "-";
        string jsonStr = (i < gt.targetCrossingFrames.size()) ? to_string(gt.targetCrossingFrames[i]) : "-";
        string diffStr = "-";
        if (i < detectedCrossingFrames.size() && i < gt.targetCrossingFrames.size()) {
            int d = detectedCrossingFrames[i] - gt.targetCrossingFrames[i];
            diffStr = (d >= 0 ? "+" : "") + to_string(d) + " kare";
        }
        cout << "  Parca #" << setw(2) << (i + 1)
             << " | Tespit Kare: " << setw(4) << detStr
             << " | JSON Kare: " << setw(4) << jsonStr
             << " | Fark: " << diffStr << endl;
    }
    cout << "==========================================================================================" << endl << endl;
}

int main() {
    Mat sablon = imread("input_images/sablon_konveyor.png", IMREAD_COLOR);
    if (sablon.empty()) {
        cout << "Hata: input_images/sablon_konveyor.png okunamadi!" << endl;
        return -1;
    }

    processConveyorVideo("1. KONVEYOR KOLAY PARCA SAYIMI",
                         "input_images/konveyor_kolay.mp4",
                         "input_images/konveyor_kolay_dogru_cevap.json",
                         "output_images/konveyor_kolay_sayim.mp4",
                         sablon);

    processConveyorVideo("2. KONVEYOR ZOR PARCA SAYIMI",
                         "input_images/konveyor_zor.mp4",
                         "input_images/konveyor_zor_dogru_cevap.json",
                         "output_images/konveyor_zor_sayim.mp4",
                         sablon);

    return 0;
}