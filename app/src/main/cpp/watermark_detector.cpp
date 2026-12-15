#include "watermark_detector.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <queue>

namespace collector {

static inline void computeSobelAt(const uint8_t* img, int w, int x, int y, float& gx, float& gy) {
    int idx = y * w + x;
    gx = static_cast<float>(img[idx + 1]) - static_cast<float>(img[idx - 1]);
    gy = static_cast<float>(img[idx + w]) - static_cast<float>(img[idx - w]);
}

std::vector<DetectedCandidate> detectStaticWatermarks(
    const std::vector<const uint8_t*>& frames,
    int w, int h
) {
    std::vector<DetectedCandidate> results;
    int N = static_cast<int>(frames.size());
    if (N < 3 || w < 32 || h < 32) return results;

    int total = w * h;
    std::vector<float> bestPg(total, 0.0f);
    std::vector<float> bestCoh(total, 0.0f);

    // Evaluate full timeline + 3 overlapping half-windows so partial-duration watermarks are detected too!
    struct Window { int start; int end; };
    std::vector<Window> windows;
    windows.push_back({0, N});
    if (N >= 8) {
        int half = N / 2;
        int q = N / 4;
        windows.push_back({0, half});
        windows.push_back({q, q + half});
        windows.push_back({N - half, N});
    }

    std::vector<float> sumGx(total);
    std::vector<float> sumGy(total);
    std::vector<float> sumGm(total);

    for (const auto& win : windows) {
        int cnt = win.end - win.start;
        if (cnt < 3) continue;
        std::fill(sumGx.begin(), sumGx.end(), 0.0f);
        std::fill(sumGy.begin(), sumGy.end(), 0.0f);
        std::fill(sumGm.begin(), sumGm.end(), 0.0f);

        for (int f = win.start; f < win.end; ++f) {
            const uint8_t* img = frames[f];
            for (int y = 1; y < h - 1; ++y) {
                int row = y * w;
                for (int x = 1; x < w - 1; ++x) {
                    int idx = row + x;
                    float gx = static_cast<float>(img[idx + 1]) - static_cast<float>(img[idx - 1]);
                    float gy = static_cast<float>(img[idx + w]) - static_cast<float>(img[idx - w]);
                    sumGx[idx] += gx;
                    sumGy[idx] += gy;
                    sumGm[idx] += std::fabs(gx) + std::fabs(gy);
                }
            }
        }

        float invN = 1.0f / static_cast<float>(cnt);
        for (int i = 0; i < total; ++i) {
            float mgx = sumGx[i] * invN;
            float mgy = sumGy[i] * invN;
            float pg = std::hypot(mgx, mgy);
            float avgGm = sumGm[i] * invN + 1e-4f;
            float coh = pg / avgGm;
            if (pg > 22.0f && coh > 0.52f) {
                if (pg * coh > bestPg[i] * bestCoh[i]) {
                    bestPg[i] = pg;
                    bestCoh[i] = coh;
                }
            }
        }
    }

    // Build binary hot map and morphologically dilate (bridge nearby letters/icon+banner without fusing background walls!)
    std::vector<uint8_t> hot(total, 0);
    for (int i = 0; i < total; ++i) {
        if (bestPg[i] > 38.0f && bestCoh[i] > 0.66f) {
            hot[i] = 1;
        }
    }

    // Tighter morphological dilation (~6px at 480x270) so icon+banner fuse cleanly without pulling distant room edges
    int radX = std::max(3, w / 72);
    int radY = std::max(3, h / 48);
    std::vector<uint8_t> tmp(total, 0);
    std::vector<uint8_t> dilated(total, 0);

    for (int y = 0; y < h; ++y) {
        int run = 0;
        int row = y * w;
        for (int x = 0; x < std::min(w, radX); ++x) run += hot[row + x];
        for (int x = 0; x < w; ++x) {
            if (x + radX < w) run += hot[row + x + radX];
            if (x - radX - 1 >= 0) run -= hot[row + x - radX - 1];
            tmp[row + x] = run > 0 ? 1 : 0;
        }
    }
    for (int x = 0; x < w; ++x) {
        int run = 0;
        for (int y = 0; y < std::min(h, radY); ++y) run += tmp[y * w + x];
        for (int y = 0; y < h; ++y) {
            if (y + radY < h) run += tmp[(y + radY) * w + x];
            if (y - radY - 1 >= 0) run -= tmp[(y - radY - 1) * w + x];
            dilated[y * w + x] = run > 0 ? 1 : 0;
        }
    }

    // Connected components on dilated map, measuring tight bbox from actual `hot` pixels inside
    std::vector<uint8_t> visited(total, 0);
    std::queue<int> q;

    for (int y = 1; y < h - 1; ++y) {
        for (int x = 1; x < w - 1; ++x) {
            int startIdx = y * w + x;
            if (!dilated[startIdx] || visited[startIdx]) continue;

            visited[startIdx] = 1;
            q.push(startIdx);

            int minX = w, minY = h, maxX = -1, maxY = -1;
            int hotCount = 0;
            float sumScore = 0.0f;

            while (!q.empty()) {
                int idx = q.front();
                q.pop();
                int cy = idx / w;
                int cx = idx % w;

                if (hot[idx]) {
                    hotCount++;
                    sumScore += bestPg[idx] * bestCoh[idx];
                    if (cx < minX) minX = cx;
                    if (cx > maxX) maxX = cx;
                    if (cy < minY) minY = cy;
                    if (cy > maxY) maxY = cy;
                }

                const int dx4[4] = {-1, 1, 0, 0};
                const int dy4[4] = {0, 0, -1, 1};
                for (int d = 0; d < 4; ++d) {
                    int nx = cx + dx4[d];
                    int ny = cy + dy4[d];
                    if (nx <= 0 || nx >= w - 1 || ny <= 0 || ny >= h - 1) continue;
                    int nIdx = ny * w + nx;
                    if (dilated[nIdx] && !visited[nIdx]) {
                        visited[nIdx] = 1;
                        q.push(nIdx);
                    }
                }
            }

            if (hotCount < 28 || maxX <= minX || maxY <= minY) continue;

            int bw = maxX - minX + 1;
            int bh = maxY - minY + 1;
            float areaRatio = static_cast<float>(bw * bh) / static_cast<float>(total);
            float wRatio = static_cast<float>(bw) / static_cast<float>(w);
            float hRatio = static_cast<float>(bh) / static_cast<float>(h);

            // Reject full-screen static backgrounds, thin letterbox bars, or sparse tall background edges
            float hotDensity = static_cast<float>(hotCount) / static_cast<float>(bw * bh);
            if (areaRatio > 0.18f) continue;
            if (hRatio > 0.45f || wRatio > 0.62f) continue;
            if (hotDensity < 0.06f) continue;
            if (bw < 10 || bh < 8) continue;

            float avgScore = sumScore / static_cast<float>(hotCount);
            if (avgScore < 34.0f) continue;

            // Add clean small padding (~4px in 480x270)
            int padX = std::max(3, w / 120);
            int padY = std::max(3, h / 80);
            int px0 = std::max(0, minX - padX);
            int py0 = std::max(0, minY - padY);
            int px1 = std::min(w - 1, maxX + padX);
            int py1 = std::min(h - 1, maxY + padY);

            DetectedCandidate cand;
            cand.normX = static_cast<float>(px0) / w;
            cand.normY = static_cast<float>(py0) / h;
            cand.normW = static_cast<float>(px1 - px0 + 1) / w;
            cand.normH = static_cast<float>(py1 - py0 + 1) / h;
            cand.confidence = std::min(0.99f, (avgScore / 90.0f) * std::min(1.0f, hotCount / 180.0f));
            cand.motionType = 0; // STATIC
            cand.seedFrameIdx = N / 2;
            results.push_back(cand);
        }
    }

    std::sort(results.begin(), results.end(), [](const DetectedCandidate& a, const DetectedCandidate& b) {
        return a.confidence > b.confidence;
    });
    if (results.size() > 5) results.resize(5);
    return results;
}

static bool overlapsStatic(float x, float y, float w, float h, const std::vector<DetectedCandidate>& statics) {
    for (const auto& s : statics) {
        float ix0 = std::max(x, s.normX);
        float iy0 = std::max(y, s.normY);
        float ix1 = std::min(x + w, s.normX + s.normW);
        float iy1 = std::min(y + h, s.normY + s.normH);
        if (ix1 > ix0 && iy1 > iy0) {
            float inter = (ix1 - ix0) * (iy1 - iy0);
            float area = std::min(w * h, s.normW * s.normH) + 1e-6f;
            if (inter / area > 0.35f) return true;
        }
    }
    return false;
}

std::vector<DetectedCandidate> detectMovingWatermarks(
    const std::vector<const uint8_t*>& frames,
    int w, int h,
    const std::vector<DetectedCandidate>& existingStatic
) {
    std::vector<DetectedCandidate> results;
    int N = static_cast<int>(frames.size());
    if (N < 5 || w < 64 || h < 64) return results;

    // Strategy (Tight Edge-Blob + Camera-Pan Rejection + Aligned Signed-Gradient Consensus):
    // 1. On 4 evenly spaced seed frames, extract compact high-contrast edge blobs ANYWHERE in the frame
    //    (covers both corner-hopping watermarks AND bouncing/drifting center watermarks!).
    // 2. Match each tight blob's gradient template across other frames, rejecting global camera pans.
    // 3. ALIGN all shifted matches and verify signed-gradient coherence across aligned crops:
    //    real moving watermarks (even semi-transparent text over changing backgrounds!) preserve identical
    //    signed edges across aligned matches while changing backgrounds cancel out!
    int total = w * h;
    std::vector<int> seedIndices = {N / 6, N / 3, (2 * N) / 3, (5 * N) / 6};
    std::vector<uint8_t> edgeMap(total);
    std::vector<uint8_t> dilated(total);
    std::vector<uint8_t> visited(total);
    std::queue<int> q;

    for (int seedIdx : seedIndices) {
        if (seedIdx < 0 || seedIdx >= N) continue;
        const uint8_t* seedImg = frames[seedIdx];

        // 1. Build strong edge map on seed frame
        std::fill(edgeMap.begin(), edgeMap.end(), 0);
        for (int y = 2; y < h - 2; ++y) {
            int row = y * w;
            for (int x = 2; x < w - 2; ++x) {
                int idx = row + x;
                float gx = static_cast<float>(seedImg[idx + 1]) - static_cast<float>(seedImg[idx - 1]);
                float gy = static_cast<float>(seedImg[idx + w]) - static_cast<float>(seedImg[idx - w]);
                if (std::hypot(gx, gy) > 58.0f) {
                    edgeMap[idx] = 1;
                }
            }
        }

        // Morphologically group nearby letters/strokes of a text/logo watermark (radX=5, radY=3 at 480x270)
        std::vector<uint8_t> tmp(total, 0);
        int radX = std::max(3, w / 96);
        int radY = std::max(2, h / 90);
        for (int y = 0; y < h; ++y) {
            int run = 0, row = y * w;
            for (int x = 0; x < std::min(w, radX); ++x) run += edgeMap[row + x];
            for (int x = 0; x < w; ++x) {
                if (x + radX < w) run += edgeMap[row + x + radX];
                if (x - radX - 1 >= 0) run -= edgeMap[row + x - radX - 1];
                tmp[row + x] = run > 0 ? 1 : 0;
            }
        }
        for (int x = 0; x < w; ++x) {
            int run = 0;
            for (int y = 0; y < std::min(h, radY); ++y) run += tmp[y * w + x];
            for (int y = 0; y < h; ++y) {
                if (y + radY < h) run += tmp[(y + radY) * w + x];
                if (y - radY - 1 >= 0) run -= tmp[(y - radY - 1) * w + x];
                dilated[y * w + x] = run > 0 ? 1 : 0;
            }
        }

        // Connected components -> tight watermark blob proposals
        struct Blob { int x0, y0, bw, bh, edgeCnt; float iso; };
        std::vector<Blob> blobs;
        std::fill(visited.begin(), visited.end(), 0);

        for (int y = 2; y < h - 2; ++y) {
            for (int x = 2; x < w - 2; ++x) {
                int sIdx = y * w + x;
                if (!dilated[sIdx] || visited[sIdx]) continue;
                visited[sIdx] = 1;
                q.push(sIdx);

                int minX = w, minY = h, maxX = -1, maxY = -1;
                int eCnt = 0;
                double sumGx = 0.0, sumGy = 0.0;

                while (!q.empty()) {
                    int idx = q.front();
                    q.pop();
                    int cy = idx / w, cx = idx % w;
                    if (edgeMap[idx]) {
                        eCnt++;
                        if (cx < minX) minX = cx;
                        if (cx > maxX) maxX = cx;
                        if (cy < minY) minY = cy;
                        if (cy > maxY) maxY = cy;
                        if (cx > 0 && cx < w - 1 && cy > 0 && cy < h - 1) {
                            sumGx += std::fabs(static_cast<float>(seedImg[idx + 1]) - seedImg[idx - 1]);
                            sumGy += std::fabs(static_cast<float>(seedImg[idx + w]) - seedImg[idx - w]);
                        }
                    }
                    const int dx4[4] = {-1, 1, 0, 0};
                    const int dy4[4] = {0, 0, -1, 1};
                    for (int d = 0; d < 4; ++d) {
                        int nx = cx + dx4[d], ny = cy + dy4[d];
                        if (nx <= 1 || nx >= w - 2 || ny <= 1 || ny >= h - 2) continue;
                        int nIdx = ny * w + nx;
                        if (dilated[nIdx] && !visited[nIdx]) {
                            visited[nIdx] = 1;
                            q.push(nIdx);
                        }
                    }
                }

                if (eCnt < 26 || maxX <= minX || maxY <= minY) continue;
                int bw = maxX - minX + 1;
                int bh = maxY - minY + 1;
                // Watermark blob size bounds (at 480x270: ~16..200px wide, ~8..85px tall)
                if (bw < 14 || bh < 8 || bw > (w * 45) / 100 || bh > (h * 35) / 100) continue;
                float density = static_cast<float>(eCnt) / static_cast<float>(bw * bh);
                if (density < 0.06f) continue;

                // Reject pure 1D horizontal/vertical lines (walls/curtains/letterbox)
                double maxG = std::max(sumGx, sumGy) + 1e-6;
                double minG = std::min(sumGx, sumGy);
                float iso = static_cast<float>(minG / maxG);
                if (iso < 0.24f) continue;

                int padX = 3, padY = 3;
                int x0 = std::max(2, minX - padX);
                int y0 = std::max(2, minY - padY);
                int x1 = std::min(w - 3, maxX + padX);
                int y1 = std::min(h - 3, maxY + padY);
                blobs.push_back({x0, y0, x1 - x0 + 1, y1 - y0 + 1, eCnt, iso});
            }
        }

        // Prioritize crisp, compact high-edge-density blobs (cap to top 18 per seed frame for <150ms speed!)
        std::sort(blobs.begin(), blobs.end(), [](const Blob& a, const Blob& b) {
            return (a.edgeCnt * a.iso) > (b.edgeCnt * b.iso);
        });
        if (blobs.size() > 18) blobs.resize(18);

        for (const auto& b : blobs) {
            float nx = static_cast<float>(b.x0) / w;
            float ny = static_cast<float>(b.y0) / h;
            float nw = static_cast<float>(b.bw) / w;
            float nh = static_cast<float>(b.bh) / h;
            if (overlapsStatic(nx, ny, nw, nh, existingStatic) || overlapsStatic(nx, ny, nw, nh, results)) {
                continue;
            }

            std::vector<uint8_t> seedPatch(b.bw * b.bh);
            for (int py = 0; py < b.bh; ++py) {
                std::memcpy(seedPatch.data() + py * b.bw, seedImg + (b.y0 + py) * w + b.x0, b.bw);
            }
            std::vector<const uint8_t*> singlePatch = {seedPatch.data()};
            GradientTemplate tmpl = buildGradientTemplate(singlePatch, b.bw, b.bh, 180);
            if (tmpl.points.size() < 28) continue;

            // Search up to 8 other frames for shifted occurrences
            struct Hit { int frameIdx; int x; int y; float score; };
            std::vector<Hit> shiftedHits;
            int staticHits = 0;
            std::vector<std::pair<int, int>> distinctCoords;

            int stride = std::max(1, N / 8);
            for (int f = 0; f < N; f += stride) {
                if (f == seedIdx) continue;
                float sameScore = matchTemplateAt(tmpl, frames[f], w, h, b.x0, b.y0);
                if (sameScore > 0.64f) {
                    staticHits++;
                    continue;
                }
                MatchResult m = searchTemplateInRegion(
                    tmpl, frames[f], w, h, 2, 2, w - b.bw - 3, h - b.bh - 3, 5
                );
                if (m.score > 0.58f) {
                    int ddx = m.x - b.x0;
                    int ddy = m.y - b.y0;
                    float dist = std::hypot(static_cast<float>(ddx), static_cast<float>(ddy));
                    if (dist < 10.0f) continue;

                    // Camera-pan discriminator: reject if global background shifted by same (ddx, ddy)
                    int bgSum = 0, bgZero = 0, bgCnt = 0;
                    for (int sy = 14; sy < h - 14; sy += 14) {
                        for (int sx = 14; sx < w - 14; sx += 14) {
                            if (sx >= b.x0 - 6 && sx <= b.x0 + b.bw + 6 && sy >= b.y0 - 6 && sy <= b.y0 + b.bh + 6) continue;
                            int nx2 = sx + ddx, ny2 = sy + ddy;
                            if (nx2 < 4 || nx2 >= w - 4 || ny2 < 4 || ny2 >= h - 4) continue;
                            bgSum += std::abs(static_cast<int>(seedImg[sy * w + sx]) - static_cast<int>(frames[f][ny2 * w + nx2]));
                            bgZero += std::abs(static_cast<int>(seedImg[sy * w + sx]) - static_cast<int>(frames[f][sy * w + sx]));
                            bgCnt++;
                        }
                    }
                    float bgShiftSad = bgCnt > 10 ? (static_cast<float>(bgSum) / bgCnt) : 99.0f;
                    float bgZeroSad = bgCnt > 10 ? (static_cast<float>(bgZero) / bgCnt) : 99.0f;
                    if (bgShiftSad < 14.0f && bgShiftSad < bgZeroSad * 0.72f) continue;

                    shiftedHits.push_back({f, m.x, m.y, m.score});
                    bool isNew = true;
                    for (const auto& p : distinctCoords) {
                        if (std::hypot(static_cast<float>(m.x - p.first), static_cast<float>(m.y - p.second)) < 10.0f) {
                            isNew = false; break;
                        }
                    }
                    if (isNew) distinctCoords.push_back({m.x, m.y});
                }
            }

            if (shiftedHits.size() < 3) continue;

            // CRITICAL CONSENSUS VERIFICATION:
            // Align the seed patch + all shifted hits and verify that the strong edges maintain high
            // signed-gradient directional coherence (> 0.68) across all aligned frames!
            // Rejects moving people/clothing/backgrounds while keeping genuine rigid overlays.
            int K = static_cast<int>(shiftedHits.size()) + 1;
            int pTot = b.bw * b.bh;
            std::vector<float> aGx(pTot, 0), aGy(pTot, 0), aGm(pTot, 0);

            auto accumPatch = [&](const uint8_t* fImg, int ox, int oy) {
                for (int py = 1; py < b.bh - 1; ++py) {
                    int fRow = (oy + py) * w + ox;
                    int pRow = py * b.bw;
                    for (int px = 1; px < b.bw - 1; ++px) {
                        float gx = static_cast<float>(fImg[fRow + px + 1]) - static_cast<float>(fImg[fRow + px - 1]);
                        float gy = static_cast<float>(fImg[fRow + px + w]) - static_cast<float>(fImg[fRow + px - w]);
                        aGx[pRow + px] += gx;
                        aGy[pRow + px] += gy;
                        aGm[pRow + px] += std::fabs(gx) + std::fabs(gy);
                    }
                }
            };
            accumPatch(seedImg, b.x0, b.y0);
            for (const auto& hit : shiftedHits) accumPatch(frames[hit.frameIdx], hit.x, hit.y);

            int coherentEdges = 0;
            float cohSum = 0.0f;
            float invK = 1.0f / static_cast<float>(K);
            for (int i = 0; i < pTot; ++i) {
                float pg = std::hypot(aGx[i] * invK, aGy[i] * invK);
                float coh = pg / (aGm[i] * invK + 1e-4f);
                if (pg > 34.0f && coh > 0.68f) {
                    coherentEdges++;
                    cohSum += coh;
                }
            }
            if (coherentEdges < 26) continue;

            float scoreAvg = 0.0f;
            for (const auto& hit : shiftedHits) scoreAvg += hit.score;
            scoreAvg /= shiftedHits.size();

            DetectedCandidate cand;
            cand.normX = nx;
            cand.normY = ny;
            cand.normW = nw;
            cand.normH = nh;
            cand.confidence = std::min(0.96f, 0.5f * scoreAvg + 0.5f * (cohSum / coherentEdges));
            cand.motionType = (distinctCoords.size() <= 2 && staticHits >= 1) ? 1 : 2;
            cand.seedFrameIdx = seedIdx;
            results.push_back(cand);
            if (results.size() >= 2) return results;
        }
    }

    return results;
}

void buildFeatherMask(const uint8_t* binaryMask, int w, int h, int featherRadius, uint8_t* outFeather) {
    int n = w * h;
    if (featherRadius <= 0) {
        std::memcpy(outFeather, binaryMask, n);
        return;
    }
    // Fast 2-pass Chamfer distance outside mask -> smooth ramp over [0..featherRadius]
    std::vector<int> dist(n, featherRadius + 2);
    for (int i = 0; i < n; ++i) {
        if (binaryMask[i] >= 128) dist[i] = 0;
    }
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            int i = y * w + x;
            int d = dist[i];
            if (x > 0) d = std::min(d, dist[i - 1] + 1);
            if (y > 0) d = std::min(d, dist[i - w] + 1);
            dist[i] = d;
        }
    }
    for (int y = h - 1; y >= 0; --y) {
        for (int x = w - 1; x >= 0; --x) {
            int i = y * w + x;
            int d = dist[i];
            if (x + 1 < w) d = std::min(d, dist[i + 1] + 1);
            if (y + 1 < h) d = std::min(d, dist[i + w] + 1);
            dist[i] = d;
        }
    }
    for (int i = 0; i < n; ++i) {
        int d = dist[i];
        if (d == 0) {
            outFeather[i] = 255;
        } else if (d <= featherRadius) {
            float t = 1.0f - static_cast<float>(d) / static_cast<float>(featherRadius + 1);
            // Smoothstep curve for invisible seam transition
            float s = t * t * (3.0f - 2.0f * t);
            outFeather[i] = static_cast<uint8_t>(std::clamp(static_cast<int>(s * 255.0f), 0, 255));
        } else {
            outFeather[i] = 0;
        }
    }
}

static void morphDilate(const std::vector<uint8_t>& src, std::vector<uint8_t>& dst, int w, int h, int rad) {
    int n = w * h;
    std::vector<uint8_t> tmp(n, 0);
    dst.assign(n, 0);
    for (int y = 0; y < h; ++y) {
        int run = 0, row = y * w;
        for (int x = 0; x < std::min(w, rad); ++x) run += (src[row + x] ? 1 : 0);
        for (int x = 0; x < w; ++x) {
            if (x + rad < w) run += (src[row + x + rad] ? 1 : 0);
            if (x - rad - 1 >= 0) run -= (src[row + x - rad - 1] ? 1 : 0);
            tmp[row + x] = run > 0 ? 255 : 0;
        }
    }
    for (int x = 0; x < w; ++x) {
        int run = 0;
        for (int y = 0; y < std::min(h, rad); ++y) run += (tmp[y * w + x] ? 1 : 0);
        for (int y = 0; y < h; ++y) {
            if (y + rad < h) run += (tmp[(y + rad) * w + x] ? 1 : 0);
            if (y - rad - 1 >= 0) run -= (tmp[(y - rad - 1) * w + x] ? 1 : 0);
            dst[y * w + x] = run > 0 ? 255 : 0;
        }
    }
}

static void morphErode(const std::vector<uint8_t>& src, std::vector<uint8_t>& dst, int w, int h, int rad) {
    int n = w * h;
    std::vector<uint8_t> tmp(n, 0);
    dst.assign(n, 0);
    for (int y = 0; y < h; ++y) {
        int zeros = 0, row = y * w;
        for (int x = 0; x < std::min(w, rad); ++x) zeros += (src[row + x] == 0 ? 1 : 0);
        for (int x = 0; x < w; ++x) {
            if (x + rad < w) zeros += (src[row + x + rad] == 0 ? 1 : 0);
            if (x - rad - 1 >= 0) zeros -= (src[row + x - rad - 1] == 0 ? 1 : 0);
            tmp[row + x] = (zeros == 0 && x >= rad && x + rad < w) ? 255 : 0;
        }
    }
    for (int x = 0; x < w; ++x) {
        int zeros = 0;
        for (int y = 0; y < std::min(h, rad); ++y) zeros += (tmp[y * w + x] == 0 ? 1 : 0);
        for (int y = 0; y < h; ++y) {
            if (y + rad < h) zeros += (tmp[(y + rad) * w + x] == 0 ? 1 : 0);
            if (y - rad - 1 >= 0) zeros -= (tmp[(y - rad - 1) * w + x] == 0 ? 1 : 0);
            dst[y * w + x] = (zeros == 0 && y >= rad && y + rad < h) ? 255 : 0;
        }
    }
}

void refineWatermarkMask(
    const std::vector<const uint8_t*>& alignedRgbFrames,
    int roiW, int roiH,
    int bx, int by, int bw, int bh,
    int dilatePx,
    uint8_t* outBinaryMask,
    uint8_t* outFeatherMask
) {
    int total = roiW * roiH;
    std::memset(outBinaryMask, 0, total);
    std::memset(outFeatherMask, 0, total);
    if (roiW < 4 || roiH < 4) return;

    int x0 = std::clamp(bx, 0, roiW - 1);
    int y0 = std::clamp(by, 0, roiH - 1);
    int x1 = std::clamp(bx + bw, x0 + 1, roiW);
    int y1 = std::clamp(by + bh, y0 + 1, roiH);
    int effW = x1 - x0;
    int effH = y1 - y0;

    int K = static_cast<int>(alignedRgbFrames.size());
    if (K < 3) {
        for (int y = y0; y < y1; ++y) {
            for (int x = x0; x < x1; ++x) {
                outBinaryMask[y * roiW + x] = 255;
            }
        }
        buildFeatherMask(outBinaryMask, roiW, roiH, 2, outFeatherMask);
        return;
    }

    // Step 1: Reference-frame directional gradient agreement filter.
    // Frame 0 is the user's reference frame where the watermark is visible. Filtering out frames
    // where the watermark is absent (e.g. clean intros/black fades) prevents dilution of persistent edges!
    std::vector<const uint8_t*> activeFrames;
    activeFrames.reserve(K);
    activeFrames.push_back(alignedRgbFrames[0]);

    if (K >= 4) {
        std::vector<uint8_t> refLum(total);
        const uint8_t* refRgb = alignedRgbFrames[0];
        for (int i = 0; i < total; ++i) {
            refLum[i] = static_cast<uint8_t>((refRgb[i * 3 + 0] * 77 + refRgb[i * 3 + 1] * 150 + refRgb[i * 3 + 2] * 29) >> 8);
        }

        struct RefEdge { int idx; float gx; float gy; float mag; };
        std::vector<RefEdge> refEdges;
        refEdges.reserve((effW * effH) / 4);
        for (int y = std::max(1, y0); y < std::min(roiH - 1, y1); ++y) {
            int row = y * roiW;
            for (int x = std::max(1, x0); x < std::min(roiW - 1, x1); ++x) {
                int idx = row + x;
                float gx = static_cast<float>(refLum[idx + 1]) - static_cast<float>(refLum[idx - 1]);
                float gy = static_cast<float>(refLum[idx + roiW]) - static_cast<float>(refLum[idx - roiW]);
                float mag = std::hypot(gx, gy);
                if (mag > 14.0f) {
                    refEdges.push_back({idx, gx, gy, mag});
                }
            }
        }

        if (refEdges.size() >= 12) {
            std::vector<uint8_t> fLum(total);
            for (int f = 1; f < K; ++f) {
                const uint8_t* rgb = alignedRgbFrames[f];
                for (int i = 0; i < total; ++i) {
                    fLum[i] = static_cast<uint8_t>((rgb[i * 3 + 0] * 77 + rgb[i * 3 + 1] * 150 + rgb[i * 3 + 2] * 29) >> 8);
                }
                double dot = 0.0, denom = 0.0;
                for (const auto& e : refEdges) {
                    float fgx = static_cast<float>(fLum[e.idx + 1]) - static_cast<float>(fLum[e.idx - 1]);
                    float fgy = static_cast<float>(fLum[e.idx + roiW]) - static_cast<float>(fLum[e.idx - roiW]);
                    float fmag = std::hypot(fgx, fgy);
                    dot += static_cast<double>(e.gx * fgx + e.gy * fgy);
                    denom += static_cast<double>(e.mag * fmag);
                }
                float agree = (denom > 1e-3) ? static_cast<float>(dot / denom) : 0.0f;
                if (agree > 0.10f) {
                    activeFrames.push_back(rgb);
                }
            }
        }
    }
    if (activeFrames.size() < 3) {
        activeFrames = alignedRgbFrames;
    }

    int M = static_cast<int>(activeFrames.size());
    float invM = 1.0f / static_cast<float>(M);

    // Step 2: Multi-channel RGB persistent signed gradient + temporal RGB statistics.
    // Checking all 3 RGB channels catches colored watermarks even on iso-luminant backgrounds!
    std::vector<float> meanR(total, 0.0f), meanG(total, 0.0f), meanB(total, 0.0f);
    std::vector<float> sumGxR(total, 0.0f), sumGyR(total, 0.0f), sumGmR(total, 0.0f);
    std::vector<float> sumGxG(total, 0.0f), sumGyG(total, 0.0f), sumGmG(total, 0.0f);
    std::vector<float> sumGxB(total, 0.0f), sumGyB(total, 0.0f), sumGmB(total, 0.0f);

    for (int f = 0; f < M; ++f) {
        const uint8_t* rgb = activeFrames[f];
        for (int i = 0; i < total; ++i) {
            meanR[i] += rgb[i * 3 + 0];
            meanG[i] += rgb[i * 3 + 1];
            meanB[i] += rgb[i * 3 + 2];
        }
        for (int y = std::max(1, y0); y < std::min(roiH - 1, y1); ++y) {
            int row = y * roiW;
            for (int x = std::max(1, x0); x < std::min(roiW - 1, x1); ++x) {
                int idx = row + x;
                int iL = (idx - 1) * 3, iR = (idx + 1) * 3;
                int iU = (idx - roiW) * 3, iD = (idx + roiW) * 3;

                float gxR = static_cast<float>(rgb[iR + 0]) - static_cast<float>(rgb[iL + 0]);
                float gyR = static_cast<float>(rgb[iD + 0]) - static_cast<float>(rgb[iU + 0]);
                sumGxR[idx] += gxR; sumGyR[idx] += gyR; sumGmR[idx] += std::fabs(gxR) + std::fabs(gyR);

                float gxG = static_cast<float>(rgb[iR + 1]) - static_cast<float>(rgb[iL + 1]);
                float gyG = static_cast<float>(rgb[iD + 1]) - static_cast<float>(rgb[iU + 1]);
                sumGxG[idx] += gxG; sumGyG[idx] += gyG; sumGmG[idx] += std::fabs(gxG) + std::fabs(gyG);

                float gxB = static_cast<float>(rgb[iR + 2]) - static_cast<float>(rgb[iL + 2]);
                float gyB = static_cast<float>(rgb[iD + 2]) - static_cast<float>(rgb[iU + 2]);
                sumGxB[idx] += gxB; sumGyB[idx] += gyB; sumGmB[idx] += std::fabs(gxB) + std::fabs(gyB);
            }
        }
    }

    for (int i = 0; i < total; ++i) {
        meanR[i] *= invM;
        meanG[i] *= invM;
        meanB[i] *= invM;
    }

    std::vector<float> rgbStd(total, 999.0f);
    std::vector<float> varR(total, 0.0f), varG(total, 0.0f), varB(total, 0.0f);
    for (int f = 0; f < M; ++f) {
        const uint8_t* rgb = activeFrames[f];
        for (int i = 0; i < total; ++i) {
            float dr = rgb[i * 3 + 0] - meanR[i];
            float dg = rgb[i * 3 + 1] - meanG[i];
            float db = rgb[i * 3 + 2] - meanB[i];
            varR[i] += dr * dr;
            varG[i] += dg * dg;
            varB[i] += db * db;
        }
    }
    for (int i = 0; i < total; ++i) {
        rgbStd[i] = (std::sqrt(varR[i] * invM) + std::sqrt(varG[i] * invM) + std::sqrt(varB[i] * invM)) / 3.0f;
    }

    // Measure exterior background std outside the user's box
    float bgStdSum = 0.0f;
    int bgCnt = 0;
    for (int y = 0; y < roiH; y += 2) {
        for (int x = 0; x < roiW; x += 2) {
            if (x >= x0 && x < x1 && y >= y0 && y < y1) continue;
            bgStdSum += rgbStd[y * roiW + x];
            bgCnt++;
        }
    }
    float avgBgStd = bgCnt > 0 ? (bgStdSum / bgCnt) : 25.0f;
    bool bgIsDynamic = (avgBgStd >= 7.0f);
    float opaqueThresh = std::clamp(avgBgStd * 0.36f, 5.0f, 14.0f);

    // Step 3: Build tight persistent edge seed map inside [x0..x1) x [y0..y1)
    std::vector<uint8_t> edgeRaw(total, 0);
    std::vector<uint8_t> opaqueCand(total, 0);

    for (int y = std::max(1, y0); y < std::min(roiH - 1, y1); ++y) {
        int row = y * roiW;
        for (int x = std::max(1, x0); x < std::min(roiW - 1, x1); ++x) {
            int i = row + x;
            float pgR = std::hypot(sumGxR[i] * invM, sumGyR[i] * invM);
            float cohR = pgR / (sumGmR[i] * invM + 1e-4f);
            float pgG = std::hypot(sumGxG[i] * invM, sumGyG[i] * invM);
            float cohG = pgG / (sumGmG[i] * invM + 1e-4f);
            float pgB = std::hypot(sumGxB[i] * invM, sumGyB[i] * invM);
            float cohB = pgB / (sumGmB[i] * invM + 1e-4f);

            float bestPg = pgR, bestCoh = cohR;
            if (pgG * cohG > bestPg * bestCoh) { bestPg = pgG; bestCoh = cohG; }
            if (pgB * cohB > bestPg * bestCoh) { bestPg = pgB; bestCoh = cohB; }

            if ((bestPg > 14.0f && bestCoh > 0.46f) || (bestPg > 9.0f && bestCoh > 0.62f)) {
                edgeRaw[i] = 255;
            }
            if (bgIsDynamic && rgbStd[i] < opaqueThresh) {
                opaqueCand[i] = 255;
            }
        }
    }

    // Suppress isolated 1px speckle noise in edgeSeed
    std::vector<uint8_t> edgeSeed(total, 0);
    for (int y = std::max(1, y0); y < std::min(roiH - 1, y1); ++y) {
        for (int x = std::max(1, x0); x < std::min(roiW - 1, x1); ++x) {
            int i = y * roiW + x;
            if (!edgeRaw[i]) continue;
            int nb = 0;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    if (dx == 0 && dy == 0) continue;
                    if (edgeRaw[(y + dy) * roiW + (x + dx)]) nb++;
                }
            }
            if (nb >= 1) edgeSeed[i] = 255;
        }
    }

    // Step 4: Mark exterior-connected background so static walls/sky can NEVER leak into opaqueCand!
    // Flood from all exterior pixels through non-edge pixels with smooth color continuity.
    std::vector<uint8_t> exteriorBg(total, 0);
    std::queue<int> q;
    for (int y = 0; y < roiH; ++y) {
        for (int x = 0; x < roiW; ++x) {
            if (x < x0 || x >= x1 || y < y0 || y >= y1) {
                int i = y * roiW + x;
                exteriorBg[i] = 1;
                q.push(i);
            }
        }
    }
    const int dx4[4] = {-1, 1, 0, 0};
    const int dy4[4] = {0, 0, -1, 1};
    while (!q.empty()) {
        int idx = q.front();
        q.pop();
        int cy = idx / roiW;
        int cx = idx % roiW;
        for (int d = 0; d < 4; ++d) {
            int nx = cx + dx4[d];
            int ny = cy + dy4[d];
            if (nx < 0 || nx >= roiW || ny < 0 || ny >= roiH) continue;
            int nIdx = ny * roiW + nx;
            if (exteriorBg[nIdx] || edgeSeed[nIdx]) continue;
            // Flood across non-edge pixels if color is continuous OR background is dynamic (not opaque watermark)
            float colDiff = std::fabs(meanR[nIdx] - meanR[idx]) +
                            std::fabs(meanG[nIdx] - meanG[idx]) +
                            std::fabs(meanB[nIdx] - meanB[idx]);
            if (!opaqueCand[nIdx] || colDiff < 32.0f) {
                exteriorBg[nIdx] = 1;
                q.push(nIdx);
            }
        }
    }

    // Step 5: Assemble tight watermark silhouette = persistent edges + non-exterior opaque interior
    // + enclosed semi-transparent interior!
    std::vector<uint8_t> rawMask(total, 0);
    std::vector<uint8_t> visited(total, 0);

    for (int y = y0; y < y1; ++y) {
        for (int x = x0; x < x1; ++x) {
            int i = y * roiW + x;
            if (edgeSeed[i]) {
                rawMask[i] = 255;
                visited[i] = 1;
                q.push(i);
            } else if (!exteriorBg[i]) {
                // Pixel strictly enclosed by persistent watermark edges (unreachable from box exterior!).
                // Include if opaque OR semi-transparent (lower temporal variance than background).
                if (opaqueCand[i] || !bgIsDynamic || rgbStd[i] < avgBgStd * 0.82f) {
                    rawMask[i] = 255;
                }
            }
        }
    }

    // Flood from persistent edges into touching non-exterior opaque pixels (fills solid opaque logos/banners)
    while (!q.empty()) {
        int idx = q.front();
        q.pop();
        int cy = idx / roiW;
        int cx = idx % roiW;
        for (int d = 0; d < 4; ++d) {
            int nx = cx + dx4[d];
            int ny = cy + dy4[d];
            if (nx < x0 || nx >= x1 || ny < y0 || ny >= y1) continue;
            int nIdx = ny * roiW + nx;
            if (!visited[nIdx] && opaqueCand[nIdx] && !exteriorBg[nIdx]) {
                visited[nIdx] = 1;
                rawMask[nIdx] = 255;
                q.push(nIdx);
            }
        }
    }

    // Step 6: Tight morphological close (seals thin stroke interiors WITHOUT fusing separate letters!)
    // + small safety dilation (covers anti-aliasing, drop shadow, and 4:2:0 chroma fringes while minimizing area!).
    int closeRad = std::clamp(std::min(effW, effH) / 36, 1, 2);
    int safeDilate = std::clamp(dilatePx, 1, 3);
    std::vector<uint8_t> closed1, closed2, finalMask;
    morphDilate(rawMask, closed1, roiW, roiH, closeRad);
    morphErode(closed1, closed2, roiW, roiH, closeRad);
    morphDilate(closed2, finalMask, roiW, roiH, safeDilate);

    int maskedCount = 0;
    int boxArea = std::max(1, effW * effH);
    int cX0 = std::max(0, x0 - safeDilate);
    int cY0 = std::max(0, y0 - safeDilate);
    int cX1 = std::min(roiW, x1 + safeDilate);
    int cY1 = std::min(roiH, y1 + safeDilate);
    for (int y = cY0; y < cY1; ++y) {
        for (int x = cX0; x < cX1; ++x) {
            int i = y * roiW + x;
            if (finalMask[i]) {
                outBinaryMask[i] = 255;
                maskedCount++;
            }
        }
    }

    // Safety fallback if watermark was invisible/too faint to separate cleanly
    if (maskedCount < static_cast<int>(boxArea * 0.015f)) {
        for (int y = y0; y < y1; ++y) {
            for (int x = x0; x < x1; ++x) {
                outBinaryMask[y * roiW + x] = 255;
            }
        }
    }

    buildFeatherMask(outBinaryMask, roiW, roiH, 2, outFeatherMask);
}

GradientTemplate buildGradientTemplate(
    const std::vector<const uint8_t*>& alignedGrayPatches,
    int pw, int ph,
    int maxPoints
) {
    GradientTemplate tmpl;
    tmpl.width = pw;
    tmpl.height = ph;
    int K = static_cast<int>(alignedGrayPatches.size());
    if (K == 0 || pw < 4 || ph < 4) return tmpl;

    int total = pw * ph;
    std::vector<float> meanGx(total, 0.0f);
    std::vector<float> meanGy(total, 0.0f);
    std::vector<float> meanGm(total, 0.0f);

    for (int f = 0; f < K; ++f) {
        const uint8_t* img = alignedGrayPatches[f];
        for (int y = 1; y < ph - 1; ++y) {
            int row = y * pw;
            for (int x = 1; x < pw - 1; ++x) {
                int i = row + x;
                float gx = static_cast<float>(img[i + 1]) - static_cast<float>(img[i - 1]);
                float gy = static_cast<float>(img[i + pw]) - static_cast<float>(img[i - pw]);
                meanGx[i] += gx;
                meanGy[i] += gy;
                meanGm[i] += std::fabs(gx) + std::fabs(gy);
            }
        }
    }

    float invK = 1.0f / static_cast<float>(K);
    struct CandPt { int16_t x; int16_t y; float gx; float gy; float strength; };
    std::vector<CandPt> cands;
    cands.reserve(total / 4);

    for (int y = 1; y < ph - 1; ++y) {
        for (int x = 1; x < pw - 1; ++x) {
            int i = y * pw + x;
            float gx = meanGx[i] * invK;
            float gy = meanGy[i] * invK;
            float pg = std::hypot(gx, gy);
            float coh = (K > 1) ? (pg / (meanGm[i] * invK + 1e-4f)) : 1.0f;
            if (pg > 22.0f && coh > 0.45f) {
                cands.push_back({static_cast<int16_t>(x), static_cast<int16_t>(y), gx, gy, pg * coh});
            }
        }
    }

    std::sort(cands.begin(), cands.end(), [](const CandPt& a, const CandPt& b) {
        return a.strength > b.strength;
    });

    // Subsample evenly from top candidates so points span the whole watermark geometry
    int take = std::min(static_cast<int>(cands.size()), maxPoints);
    int stride = (cands.size() > static_cast<size_t>(maxPoints * 2)) ? 2 : 1;
    double normSq = 0.0;
    for (int i = 0; i < static_cast<int>(cands.size()) && static_cast<int>(tmpl.points.size()) < take; i += stride) {
        const auto& c = cands[i];
        tmpl.points.push_back({c.x, c.y, c.gx, c.gy});
        normSq += c.gx * c.gx + c.gy * c.gy;
    }
    tmpl.normT = static_cast<float>(std::sqrt(normSq) + 1e-6);
    return tmpl;
}

float matchTemplateAt(
    const GradientTemplate& tmpl,
    const uint8_t* frameGray,
    int imgW, int imgH,
    int ox, int oy
) {
    if (tmpl.points.empty()) return 0.0f;
    if (ox < 1 || oy < 1 || ox + tmpl.width >= imgW - 1 || oy + tmpl.height >= imgH - 1) return -1.0f;

    float dot = 0.0f;
    float normF = 0.0f;
    for (const auto& pt : tmpl.points) {
        int x = ox + pt.dx;
        int y = oy + pt.dy;
        int idx = y * imgW + x;
        float fgx = static_cast<float>(frameGray[idx + 1]) - static_cast<float>(frameGray[idx - 1]);
        float fgy = static_cast<float>(frameGray[idx + imgW]) - static_cast<float>(frameGray[idx - imgW]);
        dot += pt.gx * fgx + pt.gy * fgy;
        normF += fgx * fgx + fgy * fgy;
    }
    if (normF < 1e-3f) return 0.0f;
    return dot / (tmpl.normT * std::sqrt(normF) + 1e-6f);
}

MatchResult searchTemplateInRegion(
    const GradientTemplate& tmpl,
    const uint8_t* frameGray,
    int imgW, int imgH,
    int minX, int minY, int maxX, int maxY,
    int coarseStep
) {
    MatchResult best;
    best.score = -1.0f;
    int x0 = std::max(1, minX);
    int y0 = std::max(1, minY);
    int x1 = std::min(imgW - tmpl.width - 2, maxX);
    int y1 = std::min(imgH - tmpl.height - 2, maxY);
    if (x1 < x0 || y1 < y0 || tmpl.points.empty()) return best;

    int step = std::max(1, coarseStep);
    for (int y = y0; y <= y1; y += step) {
        for (int x = x0; x <= x1; x += step) {
            float s = matchTemplateAt(tmpl, frameGray, imgW, imgH, x, y);
            if (s > best.score) {
                best.score = s;
                best.x = x;
                best.y = y;
            }
        }
    }

    // Fine 1px refinement around coarse peak
    if (step > 1 && best.score > 0.15f) {
        int fx0 = std::max(x0, best.x - step);
        int fy0 = std::max(y0, best.y - step);
        int fx1 = std::min(x1, best.x + step);
        int fy1 = std::min(y1, best.y + step);
        for (int y = fy0; y <= fy1; ++y) {
            for (int x = fx0; x <= fx1; ++x) {
                float s = matchTemplateAt(tmpl, frameGray, imgW, imgH, x, y);
                if (s > best.score) {
                    best.score = s;
                    best.x = x;
                    best.y = y;
                }
            }
        }
    }

    return best;
}

} // namespace collector
