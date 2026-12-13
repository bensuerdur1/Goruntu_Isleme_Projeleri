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

struct CrossingEvent {
    int frame = 0;
    string type; // "hedef", "square", "hex"
};

struct Track {
    int id = 0;
    Point2f prevCenter{0.0f, 0.0f};
    Point2f currCenter{0.0f, 0.0f};
    Rect currBox;
    float currScore = 0.0f;
    bool counted = false;
    int missedFrames = 0;
};

struct ThresholdExperiment {
    float thresh = 0.70f;
    vector<Track> tracks;
    int nextTrackId = 1;
    int totalCounted = 0;
    int hedefCounted = 0;
    int squareCounted = 0;
    int hexCounted = 0;
    int extraFalseCounted = 0;
    vector<bool> gtMatched;
};

// konveyor_zor_dogru_cevap.json içindeki tüm geçiş karelerini ve türlerini okur
vector<CrossingEvent> loadGroundTruthEvents(const string& jsonPath) {
    vector<CrossingEvent> events;
    ifstream file(jsonPath);
    if (!file.is_open()) return events;

    stringstream buffer;
    buffer << file.rdbuf();
    string text = buffer.str();

    size_t gPos = text.find("\"gecisler\"");
    if (gPos == string::npos) return events;
    size_t idx = text.find('[', gPos);
    if (idx == string::npos) return events;

    while (idx < text.size()) {
        if (text[idx] == ']') break;
        if (text[idx] == '{') {
            size_t objEnd = text.find('}', idx);
            if (objEnd == string::npos) break;
            string obj = text.substr(idx, objEnd - idx + 1);

            CrossingEvent ev;
            size_t kPos = obj.find("\"kare\"");
            if (kPos != string::npos) {
                kPos += 6;
                while (kPos < obj.size() && !isdigit(static_cast<unsigned char>(obj[kPos]))) kPos++;
                size_t kEnd = kPos;
                while (kEnd < obj.size() && isdigit(static_cast<unsigned char>(obj[kEnd]))) kEnd++;
                if (kEnd > kPos) ev.frame = stoi(obj.substr(kPos, kEnd - kPos));
            }

            size_t tPos = obj.find("\"tur\"");
            if (tPos != string::npos) {
                size_t colon = obj.find(':', tPos);
                size_t q1 = obj.find('"', colon + 1);
                size_t q2 = obj.find('"', q1 + 1);
                if (q1 != string::npos && q2 != string::npos) {
                    ev.type = obj.substr(q1 + 1, q2 - q1 - 1);
                }
            }

            if (ev.frame > 0 && !ev.type.empty()) {
                events.push_back(ev);
            }
            idx = objEnd + 1;
        } else {
            idx++;
        }
    }
    return events;
}

// Verilen korelasyon haritası üzerinde eşik + NMSBoxes ile tespit kutularını döndürür
vector<Rect> detectFromScoreMap(const Mat& scoreMap, Size tmplSize,
                                float scoreThresh, float nmsThresh,
                                vector<float>& outScores) {
    vector<Rect> candBoxes;
    vector<float> candScores;

    for (int r = 0; r < scoreMap.rows; ++r) {
        const float* rowPtr = scoreMap.ptr<float>(r);
        for (int c = 0; c < scoreMap.cols; ++c) {
            if (rowPtr[c] >= scoreThresh) {
                candBoxes.emplace_back(c, r, tmplSize.width, tmplSize.height);
                candScores.push_back(rowPtr[c]);
            }
        }
    }

    vector<int> keepIdx;
    if (!candBoxes.empty()) {
        dnn::NMSBoxes(candBoxes, candScores, scoreThresh, nmsThresh, keepIdx);
    }

    vector<Rect> finalBoxes;
    outScores.clear();
    for (int idx : keepIdx) {
        finalBoxes.push_back(candBoxes[idx]);
        outScores.push_back(candScores[idx]);
    }
    return finalBoxes;
}

// Tek bir karedeki tespitleri ilgili eşik deneyinin takipçisine işler
void updateExperiment(ThresholdExperiment& exp,
                      const vector<Rect>& detBoxes,
                      const vector<float>& detScores,
                      int frameIdx, int frameW, int tmplW, int lineX,
                      const vector<CrossingEvent>& gtEvents) {
    vector<Point2f> detCenters;
    detCenters.reserve(detBoxes.size());
    for (const auto& b : detBoxes) {
        detCenters.emplace_back(b.x + b.width * 0.5f, b.y + b.height * 0.5f);
    }

    struct PairDist {
        double dist;
        size_t tIdx;
        size_t dIdx;
    };
    vector<PairDist> pairs;
    for (size_t t = 0; t < exp.tracks.size(); ++t) {
        Point2f pred(exp.tracks[t].currCenter.x + 6.0f, exp.tracks[t].currCenter.y);
        for (size_t d = 0; d < detCenters.size(); ++d) {
            double dist = norm(pred - detCenters[d]);
            if (dist <= 32.0 && detCenters[d].x >= exp.tracks[t].currCenter.x - 10.0f) {
                pairs.push_back({dist, t, d});
            }
        }
    }
    sort(pairs.begin(), pairs.end(), [](const PairDist& a, const PairDist& b) {
        return a.dist < b.dist;
    });

    vector<bool> trackMatched(exp.tracks.size(), false);
    vector<bool> detMatched(detCenters.size(), false);

    for (const auto& p : pairs) {
        if (!trackMatched[p.tIdx] && !detMatched[p.dIdx]) {
            trackMatched[p.tIdx] = true;
            detMatched[p.dIdx] = true;

            Track& tr = exp.tracks[p.tIdx];
            tr.prevCenter = tr.currCenter;
            tr.currCenter = detCenters[p.dIdx];
            tr.currBox    = detBoxes[p.dIdx];
            tr.currScore  = detScores[p.dIdx];
            tr.missedFrames = 0;

            if (!tr.counted && tr.prevCenter.x < lineX && tr.currCenter.x >= lineX) {
                tr.counted = true;
                exp.totalCounted++;

                // JSON içindeki en yakın geçiş olayı ile tür eşleştirmesi yap
                int bestGtIdx = -1;
                int bestFrameDiff = 999;
                for (size_t g = 0; g < gtEvents.size(); ++g) {
                    if (!exp.gtMatched[g]) {
                        int diff = abs(frameIdx - gtEvents[g].frame);
                        if (diff <= 4 && diff < bestFrameDiff) {
                            bestFrameDiff = diff;
                            bestGtIdx = static_cast<int>(g);
                        }
                    }
                }

                if (bestGtIdx != -1) {
                    exp.gtMatched[bestGtIdx] = true;
                    const string& tName = gtEvents[bestGtIdx].type;
                    if (tName == "hedef")       exp.hedefCounted++;
                    else if (tName == "square") exp.squareCounted++;
                    else if (tName == "hex")    exp.hexCounted++;
                    else                        exp.extraFalseCounted++;
                } else {
                    exp.extraFalseCounted++;
                }
            }
        }
    }

    vector<Track> activeTracks;
    for (size_t t = 0; t < exp.tracks.size(); ++t) {
        if (!trackMatched[t]) {
            exp.tracks[t].missedFrames++;
            exp.tracks[t].prevCenter = exp.tracks[t].currCenter;
            exp.tracks[t].currCenter.x += 6.0f;
        }
        if (exp.tracks[t].missedFrames <= 5 && exp.tracks[t].currCenter.x <= frameW + tmplW) {
            activeTracks.push_back(exp.tracks[t]);
        }
    }
    exp.tracks = move(activeTracks);

    for (size_t d = 0; d < detCenters.size(); ++d) {
        if (!detMatched[d]) {
            Track newTr;
            newTr.id = exp.nextTrackId++;
            newTr.prevCenter = detCenters[d];
            newTr.currCenter = detCenters[d];
            newTr.currBox    = detBoxes[d];
            newTr.currScore  = detScores[d];
            newTr.counted    = (detCenters[d].x >= lineX);
            exp.tracks.push_back(newTr);
        }
    }
}

int main() {
    Mat sablonKonveyor = imread("input_images/sablon_konveyor.png", IMREAD_COLOR);
    Mat sablonFikstur  = imread("input_images/sablon_parca.png", IMREAD_COLOR);
    if (sablonKonveyor.empty() || sablonFikstur.empty()) {
        cout << "Hata: sablon_konveyor.png veya sablon_parca.png okunamadi!" << endl;
        return -1;
    }

    vector<CrossingEvent> gtEvents = loadGroundTruthEvents("input_images/konveyor_zor_dogru_cevap.json");

    // 0.50'den 0.90'a kadar 0.05 adımlarla 9 eşik deneyi hazırla
    vector<float> thresholds = {0.50f, 0.55f, 0.60f, 0.65f, 0.70f, 0.75f, 0.80f, 0.85f, 0.90f};
    vector<ThresholdExperiment> experiments(thresholds.size());
    for (size_t i = 0; i < thresholds.size(); ++i) {
        experiments[i].thresh = thresholds[i];
        experiments[i].gtMatched.assign(gtEvents.size(), false);
    }

    // Fikstür şablonu (sablon_parca.png) için ayrı deney
    ThresholdExperiment fixtureExp;
    fixtureExp.thresh = 0.72f;
    fixtureExp.gtMatched.assign(gtEvents.size(), false);
    double maxFixtureScoreOverall = -1.0;

    VideoCapture cap("input_images/konveyor_zor.mp4");
    if (!cap.isOpened()) {
        cout << "Hata: input_images/konveyor_zor.mp4 acilamadi!" << endl;
        return -1;
    }

    int frameW = static_cast<int>(cap.get(CAP_PROP_FRAME_WIDTH));
    int lineX = 480;
    float nmsThresh = 0.30f;

    Mat frame, scoreMapKonv, scoreMapFiks;
    Mat sampleVisKonv, sampleVisFiks;
    bool sampleSaved = false;
    int frameIdx = 0;

    while (cap.read(frame)) {
        // 1. Konveyör şablonu ile korelasyon haritasını kare başına 1 kez hesapla
        matchTemplate(frame, sablonKonveyor, scoreMapKonv, TM_CCOEFF_NORMED);

        for (auto& exp : experiments) {
            vector<float> scores;
            vector<Rect> boxes = detectFromScoreMap(scoreMapKonv, sablonKonveyor.size(),
                                                    exp.thresh, nmsThresh, scores);
            updateExperiment(exp, boxes, scores, frameIdx, frameW,
                             sablonKonveyor.cols, lineX, gtEvents);
        }

        // 2. Fikstür şablonunu (sablon_parca.png) aynı videoda dene
        matchTemplate(frame, sablonFikstur, scoreMapFiks, TM_CCOEFF_NORMED);
        double minV = 0.0, maxV = 0.0;
        Point maxLocFiks;
        minMaxLoc(scoreMapFiks, &minV, &maxV, nullptr, &maxLocFiks);
        maxFixtureScoreOverall = max(maxFixtureScoreOverall, maxV);

        vector<float> fiksScores;
        vector<Rect> fiksBoxes = detectFromScoreMap(scoreMapFiks, sablonFikstur.size(),
                                                    fixtureExp.thresh, nmsThresh, fiksScores);
        updateExperiment(fixtureExp, fiksBoxes, fiksScores, frameIdx, frameW,
                         sablonFikstur.cols, lineX, gtEvents);

        // Örnek karşılaştırma karesi kaydet (190. karede bant üzerinde birden fazla parça varken)
        if (frameIdx == 190 && !sampleSaved) {
            sampleVisKonv = frame.clone();
            vector<float> sKonv;
            vector<Rect> bKonv = detectFromScoreMap(scoreMapKonv, sablonKonveyor.size(),
                                                    0.72f, nmsThresh, sKonv);
            for (size_t i = 0; i < bKonv.size(); ++i) {
                rectangle(sampleVisKonv, bKonv[i], Scalar(0, 220, 0), 2);
                putText(sampleVisKonv, format("%.2f", sKonv[i]),
                        Point(bKonv[i].x, max(18, bKonv[i].y - 6)),
                        FONT_HERSHEY_SIMPLEX, 0.50, Scalar(0, 220, 0), 2, LINE_AA);
            }
            putText(sampleVisKonv, "sablon_konveyor.png | Tespit: " + to_string(bKonv.size()),
                    Point(15, 32), FONT_HERSHEY_SIMPLEX, 0.72, Scalar(0, 220, 0), 2, LINE_AA);

            sampleVisFiks = frame.clone();
            Rect bestFiksBox(maxLocFiks.x, maxLocFiks.y, sablonFikstur.cols, sablonFikstur.rows);
            rectangle(sampleVisFiks, bestFiksBox, Scalar(0, 0, 255), 2);
            putText(sampleVisFiks, format("En yuksek skor: %.2f (Esik alti)", maxV),
                    Point(bestFiksBox.x, max(18, bestFiksBox.y - 6)),
                    FONT_HERSHEY_SIMPLEX, 0.50, Scalar(0, 0, 255), 2, LINE_AA);
            putText(sampleVisFiks, "sablon_parca.png (Fikstur) | Tespit: " + to_string(fiksBoxes.size()),
                    Point(15, 32), FONT_HERSHEY_SIMPLEX, 0.72, Scalar(0, 0, 255), 2, LINE_AA);

            Mat sideBySide;
            hconcat(vector<Mat>{sampleVisKonv, sampleVisFiks}, sideBySide);
            imwrite("output_images/1_sablon_karsilastirma.jpg", sideBySide);
            sampleSaved = true;
        }

        frameIdx++;
    }
    cap.release();

    // =====================================================================
    // TABLO 1: EŞİK ANALİZİ (0.50 -> 0.90)
    // =====================================================================
    cout << "=========================================================================================================" << endl;
    cout << "1. KONVEYOR_ZOR.MP4 UZERINDE ESIK ANALIZI (0.50 - 0.90)" << endl;
    cout << "JSON Referans -> Hedef: 14 | Kare Pul (square): 4 | Somun (hex): 3 | Toplam Cizgi Gecisi: 21" << endl;
    cout << "=========================================================================================================" << endl;
    cout << left << setw(8)  << "Esik"
         << " | " << setw(13) << "Toplam Sayim"
         << " | " << setw(15) << "Hedef (/14)"
         << " | " << setw(13) << "Kacan Hedef"
         << " | " << setw(16) << "Kare Pul (/4)"
         << " | " << setw(13) << "Somun (/3)"
         << " | " << "Ekstra FP" << endl;
    cout << "---------------------------------------------------------------------------------------------------------" << endl;

    float firstMissThresh   = -1.0f;
    float firstSquareThresh = -1.0f;
    float firstHexThresh    = -1.0f;

    for (const auto& exp : experiments) {
        int missedHedef = 14 - exp.hedefCounted;
        cout << fixed << setprecision(2) << setw(8) << exp.thresh
             << " | " << setw(13) << exp.totalCounted
             << " | " << setw(15) << (to_string(exp.hedefCounted) + " / 14")
             << " | " << setw(13) << missedHedef
             << " | " << setw(16) << (to_string(exp.squareCounted) + " / 4")
             << " | " << setw(13) << (to_string(exp.hexCounted) + " / 3")
             << " | " << exp.extraFalseCounted << endl;

        if (missedHedef > 0 && firstMissThresh < 0.0f) {
            firstMissThresh = exp.thresh;
        }
        if (exp.squareCounted > 0) {
            firstSquareThresh = exp.thresh;
        }
        if (exp.hexCounted > 0) {
            firstHexThresh = exp.thresh;
        }
    }
    cout << "=========================================================================================================" << endl;
    cout << fixed << setprecision(2);
    cout << "-> Hedef parcalarin kacmaya basladigi esik          : "
         << (firstMissThresh > 0 ? to_string(firstMissThresh).substr(0, 4) : "Yok") << endl;
    cout << "-> Kare pullarin (square) yanlislikla sayildigi esik: <= "
         << (firstSquareThresh > 0 ? to_string(firstSquareThresh).substr(0, 4) : "Yok") << endl;
    cout << "-> Somunlarin (hex) yanlislikla sayildigi esik      : <= "
         << (firstHexThresh > 0 ? to_string(firstHexThresh).substr(0, 4) : "Yok") << endl;
    cout << "=========================================================================================================" << endl << endl;

    // =====================================================================
    // TABLO 2: FİKSTÜR ŞABLONU (sablon_parca.png) VİDEO DENEYİ
    // =====================================================================
    cout << "=========================================================================================================" << endl;
    cout << "2. FIKSTUR SABLONU (sablon_parca.png) KONVEYOR VİDEOSU DENEY SONUCU" << endl;
    cout << "=========================================================================================================" << endl;
    cout << fixed << setprecision(3);
    cout << "Video Boyunca Maksimum TM_CCOEFF_NORMED Skoru : " << maxFixtureScoreOverall << endl;
    cout << "Esik = 0.72 ile Sayilan Parca Sayisi          : " << fixtureExp.totalCounted << " (Beklenen Hedef: 14)" << endl;
    cout << "Karsilastirma gorseli output_images/1_sablon_karsilastirma.jpg olarak kaydedildi." << endl;
    cout << "=========================================================================================================" << endl;

    return 0;
}