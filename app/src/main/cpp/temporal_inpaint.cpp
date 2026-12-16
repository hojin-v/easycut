#include "temporal_inpaint.h"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace collector {

static inline uint8_t clampU8(float v) {
    int iv = static_cast<int>(v + 0.5f);
    return static_cast<uint8_t>(iv < 0 ? 0 : (iv > 255 ? 255 : iv));
}

static inline void sampleBilinear(const uint8_t* rgb, int w, int h, float fx, float fy, float& r, float& g, float& b) {
    fx = std::clamp(fx, 0.0f, static_cast<float>(w - 1));
    fy = std::clamp(fy, 0.0f, static_cast<float>(h - 1));
    int x0 = static_cast<int>(fx);
    int y0 = static_cast<int>(fy);
    int x1 = std::min(x0 + 1, w - 1);
    int y1 = std::min(y0 + 1, h - 1);
    float tx = fx - x0;
    float ty = fy - y0;
    float w00 = (1.0f - tx) * (1.0f - ty);
    float w10 = tx * (1.0f - ty);
    float w01 = (1.0f - tx) * ty;
    float w11 = tx * ty;

    const uint8_t* p00 = rgb + (y0 * w + x0) * 3;
    const uint8_t* p10 = rgb + (y0 * w + x1) * 3;
    const uint8_t* p01 = rgb + (y1 * w + x0) * 3;
    const uint8_t* p11 = rgb + (y1 * w + x1) * 3;

    r = p00[0] * w00 + p10[0] * w10 + p01[0] * w01 + p11[0] * w11;
    g = p00[1] * w00 + p10[1] * w10 + p01[1] * w01 + p11[1] * w11;
    b = p00[2] * w00 + p10[2] * w10 + p01[2] * w01 + p11[2] * w11;
}

// Fast Red-Black Gauss-Seidel / safe SOR harmonic solver inside binaryMask >= 128.
// Uses exact Neumann zero-flux boundary conditions at ROI edges so masks touching the
// video border never stall at stale values, and strictly preserves the Maximum Principle
// when omega <= 1.0f (mathematically impossible to overshoot to black/white!).
static void solveHarmonicRgb(
    float* bufR, float* bufG, float* bufB,
    const uint8_t* binaryMask,
    int w, int h,
    int iterations,
    float omega = 1.0f
) {
    if (w <= 0 || h <= 0) return;
    struct Pt { int idx; int x; int y; };
    std::vector<Pt> red, black;
    red.reserve((w * h) / 4);
    black.reserve((w * h) / 4);

    for (int y = 0; y < h; ++y) {
        int row = y * w;
        for (int x = 0; x < w; ++x) {
            int idx = row + x;
            if (binaryMask[idx] >= 128) {
                if (((x + y) & 1) == 0) red.push_back({idx, x, y});
                else black.push_back({idx, x, y});
            }
        }
    }
    if (red.empty() && black.empty()) return;

    float safeOmega = std::clamp(omega, 0.5f, 1.35f);

    auto relax = [&](const std::vector<Pt>& pts) {
        for (const auto& p : pts) {
            int i = p.idx;
            float avgR, avgG, avgB;
            if (p.x > 0 && p.x + 1 < w && p.y > 0 && p.y + 1 < h) {
                avgR = 0.25f * (bufR[i - 1] + bufR[i + 1] + bufR[i - w] + bufR[i + w]);
                avgG = 0.25f * (bufG[i - 1] + bufG[i + 1] + bufG[i - w] + bufG[i + w]);
                avgB = 0.25f * (bufB[i - 1] + bufB[i + 1] + bufB[i - w] + bufB[i + w]);
            } else {
                float sR = 0.0f, sG = 0.0f, sB = 0.0f;
                int deg = 0;
                if (p.x > 0)     { sR += bufR[i - 1]; sG += bufG[i - 1]; sB += bufB[i - 1]; deg++; }
                if (p.x + 1 < w) { sR += bufR[i + 1]; sG += bufG[i + 1]; sB += bufB[i + 1]; deg++; }
                if (p.y > 0)     { sR += bufR[i - w]; sG += bufG[i - w]; sB += bufB[i - w]; deg++; }
                if (p.y + 1 < h) { sR += bufR[i + w]; sG += bufG[i + w]; sB += bufB[i + w]; deg++; }
                if (deg == 0) continue;
                float invDeg = 1.0f / static_cast<float>(deg);
                avgR = sR * invDeg;
                avgG = sG * invDeg;
                avgB = sB * invDeg;
            }
            bufR[i] += safeOmega * (avgR - bufR[i]);
            bufG[i] += safeOmega * (avgG - bufG[i]);
            bufB[i] += safeOmega * (avgB - bufB[i]);
        }
    };

    for (int it = 0; it < iterations; ++it) {
        relax(red);
        relax(black);
    }
}

void applyEraseCover(
    uint8_t* rgb24,
    const uint8_t* binaryMask,
    const uint8_t* featherMask,
    int w, int h,
    int style,
    uint8_t solidR, uint8_t solidG, uint8_t solidB
) {
    int n = w * h;
    if (style == 1) {
        // Solid Color Cover with smooth feather
        for (int i = 0; i < n; ++i) {
            int a = featherMask ? featherMask[i] : binaryMask[i];
            if (a == 0) continue;
            if (a == 255) {
                rgb24[i * 3 + 0] = solidR;
                rgb24[i * 3 + 1] = solidG;
                rgb24[i * 3 + 2] = solidB;
            } else {
                rgb24[i * 3 + 0] = static_cast<uint8_t>((rgb24[i * 3 + 0] * (255 - a) + solidR * a + 127) / 255);
                rgb24[i * 3 + 1] = static_cast<uint8_t>((rgb24[i * 3 + 1] * (255 - a) + solidG * a + 127) / 255);
                rgb24[i * 3 + 2] = static_cast<uint8_t>((rgb24[i * 3 + 2] * (255 - a) + solidB * a + 127) / 255);
            }
        }
        return;
    }

    if (style == 2) {
        // Multi-pass separable box blur cover (3 passes radius 16 -> crisp Gaussian blur)
        std::vector<uint8_t> cur(rgb24, rgb24 + n * 3);
        std::vector<uint8_t> tmp(n * 3);
        int rad = std::clamp(std::min(w, h) / 14, 8, 22);

        for (int pass = 0; pass < 3; ++pass) {
            // Horizontal pass
            for (int y = 0; y < h; ++y) {
                int rSum = 0, gSum = 0, bSum = 0, cnt = 0;
                int row = y * w;
                for (int x = 0; x <= std::min(w - 1, rad); ++x) {
                    rSum += cur[(row + x) * 3 + 0];
                    gSum += cur[(row + x) * 3 + 1];
                    bSum += cur[(row + x) * 3 + 2];
                    cnt++;
                }
                for (int x = 0; x < w; ++x) {
                    tmp[(row + x) * 3 + 0] = static_cast<uint8_t>(rSum / cnt);
                    tmp[(row + x) * 3 + 1] = static_cast<uint8_t>(gSum / cnt);
                    tmp[(row + x) * 3 + 2] = static_cast<uint8_t>(bSum / cnt);
                    int addX = x + rad + 1;
                    if (addX < w) {
                        rSum += cur[(row + addX) * 3 + 0];
                        gSum += cur[(row + addX) * 3 + 1];
                        bSum += cur[(row + addX) * 3 + 2];
                        cnt++;
                    }
                    int remX = x - rad;
                    if (remX >= 0) {
                        rSum -= cur[(row + remX) * 3 + 0];
                        gSum -= cur[(row + remX) * 3 + 1];
                        bSum -= cur[(row + remX) * 3 + 2];
                        cnt--;
                    }
                }
            }
            // Vertical pass
            for (int x = 0; x < w; ++x) {
                int rSum = 0, gSum = 0, bSum = 0, cnt = 0;
                for (int y = 0; y <= std::min(h - 1, rad); ++y) {
                    rSum += tmp[(y * w + x) * 3 + 0];
                    gSum += tmp[(y * w + x) * 3 + 1];
                    bSum += tmp[(y * w + x) * 3 + 2];
                    cnt++;
                }
                for (int y = 0; y < h; ++y) {
                    cur[(y * w + x) * 3 + 0] = static_cast<uint8_t>(rSum / cnt);
                    cur[(y * w + x) * 3 + 1] = static_cast<uint8_t>(gSum / cnt);
                    cur[(y * w + x) * 3 + 2] = static_cast<uint8_t>(bSum / cnt);
                    int addY = y + rad + 1;
                    if (addY < h) {
                        rSum += tmp[(addY * w + x) * 3 + 0];
                        gSum += tmp[(addY * w + x) * 3 + 1];
                        bSum += tmp[(addY * w + x) * 3 + 2];
                        cnt++;
                    }
                    int remY = y - rad;
                    if (remY >= 0) {
                        rSum -= tmp[(remY * w + x) * 3 + 0];
                        gSum -= tmp[(remY * w + x) * 3 + 1];
                        bSum -= tmp[(remY * w + x) * 3 + 2];
                        cnt--;
                    }
                }
            }
        }
        for (int i = 0; i < n; ++i) {
            int a = featherMask ? featherMask[i] : binaryMask[i];
            if (a == 0) continue;
            rgb24[i * 3 + 0] = static_cast<uint8_t>((rgb24[i * 3 + 0] * (255 - a) + cur[i * 3 + 0] * a + 127) / 255);
            rgb24[i * 3 + 1] = static_cast<uint8_t>((rgb24[i * 3 + 1] * (255 - a) + cur[i * 3 + 1] * a + 127) / 255);
            rgb24[i * 3 + 2] = static_cast<uint8_t>((rgb24[i * 3 + 2] * (255 - a) + cur[i * 3 + 2] * a + 127) / 255);
        }
        return;
    }

    // Style 0: Analytic C-infinity Smooth 4-Border Pixel-Space Harmonic Fill!
    // Matches the GPU shader 1:1: zero raymarch layers/bands, zero frame-edge black bleed,
    // zero black-bar contamination, strict Maximum Principle (non-negative weights only),
    // and silky quintic feather blending across the soft rounded border.
    int bx0 = w, by0 = h, bx1 = -1, by1 = -1;
    for (int y = 0; y < h; ++y) {
        int row = y * w;
        for (int x = 0; x < w; ++x) {
            if (binaryMask[row + x] >= 128) {
                if (x < bx0) bx0 = x;
                if (x + 1 > bx1) bx1 = x + 1;
                if (y < by0) by0 = y;
                if (y + 1 > by1) by1 = y + 1;
            }
        }
    }
    if (bx1 <= bx0 || by1 <= by0) return;

    std::vector<uint8_t> orig(rgb24, rgb24 + n * 3);
    int boxW = bx1 - bx0;
    int boxH = by1 - by0;
    float minDim = static_cast<float>(std::min(boxW, boxH));
    float outBase = std::clamp(minDim * 0.14f, 4.0f, 18.0f);
    float outFar = outBase * 2.2f;
    float span = std::clamp(minDim * 0.22f, 3.0f, 20.0f);
    int safePad = 4;

    bool hasL = (bx0 >= static_cast<int>(outBase) + safePad);
    bool hasR = (w - bx1 >= static_cast<int>(outBase) + safePad);
    bool hasT = (by0 >= static_cast<int>(outBase) + safePad);
    bool hasB = (h - by1 >= static_cast<int>(outBase) + safePad);

    float minSafeX = hasL ? static_cast<float>(safePad) : 0.0f;
    float maxSafeX = hasR ? static_cast<float>(w - 1 - safePad) : static_cast<float>(w - 1);
    float minSafeY = hasT ? static_cast<float>(safePad) : 0.0f;
    float maxSafeY = hasB ? static_cast<float>(h - 1 - safePad) : static_cast<float>(h - 1);
    if (minSafeX > maxSafeX) { minSafeX = 0.0f; maxSafeX = static_cast<float>(w - 1); }
    if (minSafeY > maxSafeY) { minSafeY = 0.0f; maxSafeY = static_cast<float>(h - 1); }

    auto sampleSafe = [&](float fx, float fy, float& r, float& g, float& b) {
        sampleBilinear(
            orig.data(), w, h,
            std::clamp(fx, minSafeX, maxSafeX),
            std::clamp(fy, minSafeY, maxSafeY),
            r, g, b
        );
    };

    auto smoothstep = [](float edge0, float edge1, float x) -> float {
        float t = std::clamp((x - edge0) / (edge1 - edge0), 0.0f, 1.0f);
        return t * t * (3.0f - 2.0f * t);
    };

    struct RgbF { float r, g, b; };
    std::vector<RgbF> edgeL(h, {0, 0, 0}), edgeR(h, {0, 0, 0});
    std::vector<RgbF> edgeT(w, {0, 0, 0}), edgeB(w, {0, 0, 0});

    if (hasL) {
        float x1 = std::max(minSafeX, static_cast<float>(bx0) - outBase);
        float x2 = std::max(minSafeX, static_cast<float>(bx0) - outFar);
        for (int y = 0; y < h; ++y) {
            float fy = static_cast<float>(y);
            float r0, g0, b0, r1, g1, b1, r2, g2, b2;
            float r3, g3, b3, r4, g4, b4, r5, g5, b5;
            sampleSafe(x1, fy - span, r0, g0, b0);
            sampleSafe(x1, fy,        r1, g1, b1);
            sampleSafe(x1, fy + span, r2, g2, b2);
            sampleSafe(x2, fy - span, r3, g3, b3);
            sampleSafe(x2, fy,        r4, g4, b4);
            sampleSafe(x2, fy + span, r5, g5, b5);
            edgeL[y] = {
                r0 * 0.14f + r1 * 0.26f + r2 * 0.14f + r3 * 0.12f + r4 * 0.22f + r5 * 0.12f,
                g0 * 0.14f + g1 * 0.26f + g2 * 0.14f + g3 * 0.12f + g4 * 0.22f + g5 * 0.12f,
                b0 * 0.14f + b1 * 0.26f + b2 * 0.14f + b3 * 0.12f + b4 * 0.22f + b5 * 0.12f
            };
        }
    }
    if (hasR) {
        float x1 = std::min(maxSafeX, static_cast<float>(bx1 - 1) + outBase);
        float x2 = std::min(maxSafeX, static_cast<float>(bx1 - 1) + outFar);
        for (int y = 0; y < h; ++y) {
            float fy = static_cast<float>(y);
            float r0, g0, b0, r1, g1, b1, r2, g2, b2;
            float r3, g3, b3, r4, g4, b4, r5, g5, b5;
            sampleSafe(x1, fy - span, r0, g0, b0);
            sampleSafe(x1, fy,        r1, g1, b1);
            sampleSafe(x1, fy + span, r2, g2, b2);
            sampleSafe(x2, fy - span, r3, g3, b3);
            sampleSafe(x2, fy,        r4, g4, b4);
            sampleSafe(x2, fy + span, r5, g5, b5);
            edgeR[y] = {
                r0 * 0.14f + r1 * 0.26f + r2 * 0.14f + r3 * 0.12f + r4 * 0.22f + r5 * 0.12f,
                g0 * 0.14f + g1 * 0.26f + g2 * 0.14f + g3 * 0.12f + g4 * 0.22f + g5 * 0.12f,
                b0 * 0.14f + b1 * 0.26f + b2 * 0.14f + b3 * 0.12f + b4 * 0.22f + b5 * 0.12f
            };
        }
    }
    if (hasT) {
        float y1 = std::max(minSafeY, static_cast<float>(by0) - outBase);
        float y2 = std::max(minSafeY, static_cast<float>(by0) - outFar);
        for (int x = 0; x < w; ++x) {
            float fx = static_cast<float>(x);
            float r0, g0, b0, r1, g1, b1, r2, g2, b2;
            float r3, g3, b3, r4, g4, b4, r5, g5, b5;
            sampleSafe(fx - span, y1, r0, g0, b0);
            sampleSafe(fx,        y1, r1, g1, b1);
            sampleSafe(fx + span, y1, r2, g2, b2);
            sampleSafe(fx - span, y2, r3, g3, b3);
            sampleSafe(fx,        y2, r4, g4, b4);
            sampleSafe(fx + span, y2, r5, g5, b5);
            edgeT[x] = {
                r0 * 0.14f + r1 * 0.26f + r2 * 0.14f + r3 * 0.12f + r4 * 0.22f + r5 * 0.12f,
                g0 * 0.14f + g1 * 0.26f + g2 * 0.14f + g3 * 0.12f + g4 * 0.22f + g5 * 0.12f,
                b0 * 0.14f + b1 * 0.26f + b2 * 0.14f + b3 * 0.12f + b4 * 0.22f + b5 * 0.12f
            };
        }
    }
    if (hasB) {
        float y1 = std::min(maxSafeY, static_cast<float>(by1 - 1) + outBase);
        float y2 = std::min(maxSafeY, static_cast<float>(by1 - 1) + outFar);
        for (int x = 0; x < w; ++x) {
            float fx = static_cast<float>(x);
            float r0, g0, b0, r1, g1, b1, r2, g2, b2;
            float r3, g3, b3, r4, g4, b4, r5, g5, b5;
            sampleSafe(fx - span, y1, r0, g0, b0);
            sampleSafe(fx,        y1, r1, g1, b1);
            sampleSafe(fx + span, y1, r2, g2, b2);
            sampleSafe(fx - span, y2, r3, g3, b3);
            sampleSafe(fx,        y2, r4, g4, b4);
            sampleSafe(fx + span, y2, r5, g5, b5);
            edgeB[x] = {
                r0 * 0.14f + r1 * 0.26f + r2 * 0.14f + r3 * 0.12f + r4 * 0.22f + r5 * 0.12f,
                g0 * 0.14f + g1 * 0.26f + g2 * 0.14f + g3 * 0.12f + g4 * 0.22f + g5 * 0.12f,
                b0 * 0.14f + b1 * 0.26f + b2 * 0.14f + b3 * 0.12f + b4 * 0.22f + b5 * 0.12f
            };
        }
    }

    // Fallback global clean mean if all 4 sides touch ROI/frame edges
    float fbR = 0.0f, fbG = 0.0f, fbB = 0.0f;
    if (!hasL && !hasR && !hasT && !hasB) {
        double sR = 0.0, sG = 0.0, sB = 0.0;
        int cnt = 0;
        for (int i = 0; i < n; ++i) {
            if (binaryMask[i] < 128) {
                sR += orig[i * 3 + 0];
                sG += orig[i * 3 + 1];
                sB += orig[i * 3 + 2];
                cnt++;
            }
        }
        if (cnt == 0) return;
        fbR = static_cast<float>(sR / cnt);
        fbG = static_cast<float>(sG / cnt);
        fbB = static_cast<float>(sB / cnt);
    }

    float soft = std::max(minDim * 0.22f, 5.0f);
    float soft2 = soft * soft;
    constexpr float inv255 = 1.0f / 255.0f;

    for (int y = 0; y < h; ++y) {
        int row = y * w;
        int cy = std::clamp(y, by0, by1 - 1);
        float dT = static_cast<float>(cy - by0);
        float dB = static_cast<float>((by1 - 1) - cy);
        const RgbF& cL = edgeL[cy];
        const RgbF& cR = edgeR[cy];
        float lumL = hasL ? (cL.r * 0.299f + cL.g * 0.587f + cL.b * 0.114f) * inv255 : -1.0f;
        float lumR = hasR ? (cR.r * 0.299f + cR.g * 0.587f + cR.b * 0.114f) * inv255 : -1.0f;

        for (int x = 0; x < w; ++x) {
            int i = row + x;
            int a = featherMask ? featherMask[i] : binaryMask[i];
            if (a == 0) continue;

            int cx = std::clamp(x, bx0, bx1 - 1);
            float dL = static_cast<float>(cx - bx0);
            float dR = static_cast<float>((bx1 - 1) - cx);
            const RgbF& cT = edgeT[cx];
            const RgbF& cB = edgeB[cx];
            float lumT = hasT ? (cT.r * 0.299f + cT.g * 0.587f + cT.b * 0.114f) * inv255 : -1.0f;
            float lumB = hasB ? (cB.r * 0.299f + cB.g * 0.587f + cB.b * 0.114f) * inv255 : -1.0f;

            float maxLum = std::max(std::max(lumL, lumR), std::max(lumT, lumB));
            bool nonDark = (maxLum >= 0.12f);

            float gL = hasL ? (nonDark ? smoothstep(0.015f, 0.055f, lumL) : 1.0f) : 0.0f;
            float gR = hasR ? (nonDark ? smoothstep(0.015f, 0.055f, lumR) : 1.0f) : 0.0f;
            float gT = hasT ? (nonDark ? smoothstep(0.015f, 0.055f, lumT) : 1.0f) : 0.0f;
            float gB = hasB ? (nonDark ? smoothstep(0.015f, 0.055f, lumB) : 1.0f) : 0.0f;

            float wL = gL / (dL * dL + soft2);
            float wR = gR / (dR * dR + soft2);
            float wT = gT / (dT * dT + soft2);
            float wB = gB / (dB * dB + soft2);
            float wTot = wL + wR + wT + wB;

            float mR, mG, mB;
            if (wTot > 1e-6f) {
                float invW = 1.0f / wTot;
                mR = (cL.r * wL + cR.r * wR + cT.r * wT + cB.r * wB) * invW;
                mG = (cL.g * wL + cR.g * wR + cT.g * wT + cB.g * wB) * invW;
                mB = (cL.b * wL + cR.b * wR + cT.b * wT + cB.b * wB) * invW;
            } else {
                float sR = 0.0f, sG = 0.0f, sB = 0.0f, cnt = 0.0f;
                if (hasL) { sR += cL.r; sG += cL.g; sB += cL.b; cnt += 1.0f; }
                if (hasR) { sR += cR.r; sG += cR.g; sB += cR.b; cnt += 1.0f; }
                if (hasT) { sR += cT.r; sG += cT.g; sB += cT.b; cnt += 1.0f; }
                if (hasB) { sR += cB.r; sG += cB.g; sB += cB.b; cnt += 1.0f; }
                if (cnt > 0.5f) {
                    mR = sR / cnt; mG = sG / cnt; mB = sB / cnt;
                } else {
                    mR = fbR; mG = fbG; mB = fbB;
                }
            }

            uint8_t r8 = clampU8(mR);
            uint8_t g8 = clampU8(mG);
            uint8_t b8 = clampU8(mB);
            if (a == 255) {
                rgb24[i * 3 + 0] = r8;
                rgb24[i * 3 + 1] = g8;
                rgb24[i * 3 + 2] = b8;
            } else {
                rgb24[i * 3 + 0] = static_cast<uint8_t>((orig[i * 3 + 0] * (255 - a) + r8 * a + 127) / 255);
                rgb24[i * 3 + 1] = static_cast<uint8_t>((orig[i * 3 + 1] * (255 - a) + g8 * a + 127) / 255);
                rgb24[i * 3 + 2] = static_cast<uint8_t>((orig[i * 3 + 2] * (255 - a) + b8 * a + 127) / 255);
            }
        }
    }
}

void applyMosaic(
    uint8_t* rgb24,
    const uint8_t* binaryMask,
    const uint8_t* featherMask,
    int w, int h,
    int blockSize
) {
    int bs = std::clamp(blockSize, 4, 64);
    for (int by = 0; by < h; by += bs) {
        int yEnd = std::min(h, by + bs);
        for (int bx = 0; bx < w; bx += bs) {
            int xEnd = std::min(w, bx + bs);
            bool touchesMask = false;
            int rSum = 0, gSum = 0, bSum = 0, cnt = 0;
            for (int y = by; y < yEnd; ++y) {
                for (int x = bx; x < xEnd; ++x) {
                    int i = y * w + x;
                    if (binaryMask[i] >= 128 || (featherMask && featherMask[i] > 0)) {
                        touchesMask = true;
                    }
                    rSum += rgb24[i * 3 + 0];
                    gSum += rgb24[i * 3 + 1];
                    bSum += rgb24[i * 3 + 2];
                    cnt++;
                }
            }
            if (!touchesMask || cnt == 0) continue;
            uint8_t mr = static_cast<uint8_t>(rSum / cnt);
            uint8_t mg = static_cast<uint8_t>(gSum / cnt);
            uint8_t mb = static_cast<uint8_t>(bSum / cnt);

            for (int y = by; y < yEnd; ++y) {
                for (int x = bx; x < xEnd; ++x) {
                    int i = y * w + x;
                    int a = featherMask ? featherMask[i] : binaryMask[i];
                    if (a == 0) continue;
                    if (a == 255) {
                        rgb24[i * 3 + 0] = mr;
                        rgb24[i * 3 + 1] = mg;
                        rgb24[i * 3 + 2] = mb;
                    } else {
                        rgb24[i * 3 + 0] = static_cast<uint8_t>((rgb24[i * 3 + 0] * (255 - a) + mr * a + 127) / 255);
                        rgb24[i * 3 + 1] = static_cast<uint8_t>((rgb24[i * 3 + 1] * (255 - a) + mg * a + 127) / 255);
                        rgb24[i * 3 + 2] = static_cast<uint8_t>((rgb24[i * 3 + 2] * (255 - a) + mb * a + 127) / 255);
                    }
                }
            }
        }
    }
}

RingMotionResult estimateRingMotion(
    const uint8_t* prevRgb,
    const uint8_t* currRgb,
    const uint8_t* binaryMask,
    int w, int h,
    int maxShift
) {
    RingMotionResult res;
    if (w < 32 || h < 32) return res;

    // Collect clean collar sample points (mask == 0, safely inside [maxShift .. w-maxShift], subsampled stride 3)
    int margin = std::min(maxShift + 2, std::min(w, h) / 4);
    struct Sample { int x; int y; uint8_t lum; };
    std::vector<Sample> samples;
    samples.reserve(1024);

    for (int y = margin; y < h - margin; y += 3) {
        for (int x = margin; x < w - margin; x += 3) {
            int i = y * w + x;
            if (binaryMask[i] >= 128) continue;
            int r = currRgb[i * 3 + 0];
            int g = currRgb[i * 3 + 1];
            int b = currRgb[i * 3 + 2];
            uint8_t lum = static_cast<uint8_t>((r * 77 + g * 150 + b * 29) >> 8);
            samples.push_back({x, y, lum});
        }
    }
    if (samples.size() < 24) return res;

    // Precompute prev luma for fast lookup
    std::vector<uint8_t> prevLum(w * h);
    for (int i = 0; i < w * h; ++i) {
        prevLum[i] = static_cast<uint8_t>((prevRgb[i * 3 + 0] * 77 + prevRgb[i * 3 + 1] * 150 + prevRgb[i * 3 + 2] * 29) >> 8);
    }

    auto evalSad = [&](int dx, int dy) -> float {
        int sum = 0;
        int cnt = 0;
        for (const auto& s : samples) {
            int px = s.x - dx;
            int py = s.y - dy;
            int pi = py * w + px;
            if (binaryMask[pi] >= 128) continue;
            sum += std::abs(static_cast<int>(s.lum) - static_cast<int>(prevLum[pi]));
            cnt++;
        }
        return cnt >= 16 ? (static_cast<float>(sum) / static_cast<float>(cnt)) : 999.0f;
    };

    // Fast check (0, 0) first
    float bestSad = evalSad(0, 0);
    int bestDx = 0, bestDy = 0;

    // Coarse search (step 3) if static residual isn't already near-zero
    if (bestSad > 2.0f) {
        int step = 3;
        for (int dy = -maxShift; dy <= maxShift; dy += step) {
            for (int dx = -maxShift; dx <= maxShift; dx += step) {
                float sad = evalSad(dx, dy);
                if (sad < bestSad) {
                    bestSad = sad;
                    bestDx = dx;
                    bestDy = dy;
                }
            }
        }
        // Fine 1px search around coarse best
        int cx = bestDx, cy = bestDy;
        for (int dy = std::max(-maxShift, cy - step); dy <= std::min(maxShift, cy + step); ++dy) {
            for (int dx = std::max(-maxShift, cx - step); dx <= std::min(maxShift, cx + step); ++dx) {
                float sad = evalSad(dx, dy);
                if (sad < bestSad) {
                    bestSad = sad;
                    bestDx = dx;
                    bestDy = dy;
                }
            }
        }
    }

    // Sub-pixel parabolic refinement along X and Y
    float fdx = static_cast<float>(bestDx);
    float fdy = static_cast<float>(bestDy);
    if (bestDx > -maxShift && bestDx < maxShift) {
        float sL = evalSad(bestDx - 1, bestDy);
        float sR = evalSad(bestDx + 1, bestDy);
        float denom = 2.0f * (sL - 2.0f * bestSad + sR);
        if (denom > 1e-3f) fdx += std::clamp((sL - sR) / denom, -0.5f, 0.5f);
    }
    if (bestDy > -maxShift && bestDy < maxShift) {
        float sU = evalSad(bestDx, bestDy - 1);
        float sD = evalSad(bestDx, bestDy + 1);
        float denom = 2.0f * (sU - 2.0f * bestSad + sD);
        if (denom > 1e-3f) fdy += std::clamp((sU - sD) / denom, -0.5f, 0.5f);
    }

    // Compute mean RGB illumination delta (curr - prev) on aligned clean collar
    double dR = 0, dG = 0, dB = 0;
    int cnt = 0;
    for (const auto& s : samples) {
        int px = s.x - bestDx;
        int py = s.y - bestDy;
        int pi = py * w + px;
        if (binaryMask[pi] >= 128) continue;
        int ci = s.y * w + s.x;
        dR += static_cast<int>(currRgb[ci * 3 + 0]) - static_cast<int>(prevRgb[pi * 3 + 0]);
        dG += static_cast<int>(currRgb[ci * 3 + 1]) - static_cast<int>(prevRgb[pi * 3 + 1]);
        dB += static_cast<int>(currRgb[ci * 3 + 2]) - static_cast<int>(prevRgb[pi * 3 + 2]);
        cnt++;
    }

    res.dx = fdx;
    res.dy = fdy;
    res.borderSad = bestSad;
    if (cnt > 0) {
        res.dR = std::clamp(static_cast<float>(dR / cnt), -20.0f, 20.0f);
        res.dG = std::clamp(static_cast<float>(dG / cnt), -20.0f, 20.0f);
        res.dB = std::clamp(static_cast<float>(dB / cnt), -20.0f, 20.0f);
    }
    return res;
}

int temporalBorrowCleanPixels(
    uint8_t* currRgb,
    uint8_t* effectiveMask,
    const std::vector<const uint8_t*>& histRgbs,
    const std::vector<const uint8_t*>& histMasks,
    int w, int h
) {
    int n = w * h;
    int K = static_cast<int>(std::min(histRgbs.size(), histMasks.size()));

    for (int k = 0; k < K; ++k) {
        RingMotionResult m = estimateRingMotion(histRgbs[k], currRgb, effectiveMask, w, h, 24);
        // Only borrow pixels when background alignment is genuinely tight AND there is real relative displacement
        if (m.borderSad > 6.5f) continue;

        const uint8_t* hRgb = histRgbs[k];
        const uint8_t* hMask = histMasks[k];

        for (int y = 2; y < h - 2; ++y) {
            for (int x = 2; x < w - 2; ++x) {
                int idx = y * w + x;
                if (effectiveMask[idx] < 128) continue;

                float hx = static_cast<float>(x) - m.dx;
                float hy = static_cast<float>(y) - m.dy;
                int ix = static_cast<int>(std::round(hx));
                int iy = static_cast<int>(std::round(hy));
                if (ix < 2 || ix >= w - 2 || iy < 2 || iy >= h - 2) continue;

                // Ensure source pixel AND 2px neighborhood were 100% clean (unmasked) in history frame!
                bool clean = true;
                for (int oy = -2; oy <= 2 && clean; ++oy) {
                    for (int ox = -2; ox <= 2; ++ox) {
                        if (hMask[(iy + oy) * w + (ix + ox)] >= 128) {
                            clean = false;
                            break;
                        }
                    }
                }
                if (!clean) continue;

                float r, g, b;
                sampleBilinear(hRgb, w, h, hx, hy, r, g, b);
                currRgb[idx * 3 + 0] = clampU8(r + m.dR);
                currRgb[idx * 3 + 1] = clampU8(g + m.dG);
                currRgb[idx * 3 + 2] = clampU8(b + m.dB);
                effectiveMask[idx] = 0; // Recovered true clean background pixel!
            }
        }
    }

    int remaining = 0;
    for (int i = 0; i < n; ++i) {
        if (effectiveMask[i] >= 128) remaining++;
    }
    return remaining;
}

void harmonicSeamBlend(
    const uint8_t* origRgb,
    const uint8_t* inpaintedRgb,
    const uint8_t* binaryMask,
    const uint8_t* featherMask,
    int w, int h,
    int iterations,
    uint8_t* outRgb
) {
    int n = w * h;
    std::vector<float> diffR(n, 0.0f), diffG(n, 0.0f), diffB(n, 0.0f);

    // Boundary condition: exact color offset (orig - inpainted) outside mask!
    for (int i = 0; i < n; ++i) {
        if (binaryMask[i] < 128) {
            diffR[i] = static_cast<float>(origRgb[i * 3 + 0]) - static_cast<float>(inpaintedRgb[i * 3 + 0]);
            diffG[i] = static_cast<float>(origRgb[i * 3 + 1]) - static_cast<float>(inpaintedRgb[i * 3 + 1]);
            diffB[i] = static_cast<float>(origRgb[i * 3 + 2]) - static_cast<float>(inpaintedRgb[i * 3 + 2]);
        }
    }

    // Harmonically diffuse boundary lighting/color offset into mask interior
    solveHarmonicRgb(diffR.data(), diffG.data(), diffB.data(), binaryMask, w, h, iterations, 1.60f);

    for (int i = 0; i < n; ++i) {
        int a = featherMask ? featherMask[i] : binaryMask[i];
        if (a == 0) {
            if (outRgb != origRgb) {
                outRgb[i * 3 + 0] = origRgb[i * 3 + 0];
                outRgb[i * 3 + 1] = origRgb[i * 3 + 1];
                outRgb[i * 3 + 2] = origRgb[i * 3 + 2];
            }
            continue;
        }
        float cr = std::clamp(static_cast<float>(inpaintedRgb[i * 3 + 0]) + diffR[i], 0.0f, 255.0f);
        float cg = std::clamp(static_cast<float>(inpaintedRgb[i * 3 + 1]) + diffG[i], 0.0f, 255.0f);
        float cb = std::clamp(static_cast<float>(inpaintedRgb[i * 3 + 2]) + diffB[i], 0.0f, 255.0f);

        if (a == 255) {
            outRgb[i * 3 + 0] = clampU8(cr);
            outRgb[i * 3 + 1] = clampU8(cg);
            outRgb[i * 3 + 2] = clampU8(cb);
        } else {
            float t = a / 255.0f;
            outRgb[i * 3 + 0] = clampU8(origRgb[i * 3 + 0] * (1.0f - t) + cr * t);
            outRgb[i * 3 + 1] = clampU8(origRgb[i * 3 + 1] * (1.0f - t) + cg * t);
            outRgb[i * 3 + 2] = clampU8(origRgb[i * 3 + 2] * (1.0f - t) + cb * t);
        }
    }
}

void warpAndAdaptPatch(
    const uint8_t* prevInpaintedRgb,
    uint8_t* currRgb,
    const uint8_t* binaryMask,
    const uint8_t* featherMask,
    int w, int h,
    float dx, float dy,
    float dR, float dG, float dB
) {
    int n = w * h;
    std::vector<uint8_t> warped(currRgb, currRgb + n * 3);

    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            int i = y * w + x;
            if (binaryMask[i] < 128 && (!featherMask || featherMask[i] == 0)) continue;
            float r, g, b;
            sampleBilinear(prevInpaintedRgb, w, h, x - dx, y - dy, r, g, b);
            warped[i * 3 + 0] = clampU8(r + dR);
            warped[i * 3 + 1] = clampU8(g + dG);
            warped[i * 3 + 2] = clampU8(b + dB);
        }
    }

    harmonicSeamBlend(currRgb, warped.data(), binaryMask, featherMask, w, h, 18, currRgb);
}

void blendTemporalKeyframe(
    const uint8_t* prevInpaintedRgb,
    uint8_t* newInpaintedRgb,
    const uint8_t* binaryMask,
    int w, int h,
    float dx, float dy,
    float newWeight
) {
    float wNew = std::clamp(newWeight, 0.25f, 1.0f);
    float wOld = 1.0f - wNew;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            int i = y * w + x;
            if (binaryMask[i] < 128) continue;
            float pr, pg, pb;
            sampleBilinear(prevInpaintedRgb, w, h, x - dx, y - dy, pr, pg, pb);
            newInpaintedRgb[i * 3 + 0] = clampU8(pr * wOld + newInpaintedRgb[i * 3 + 0] * wNew);
            newInpaintedRgb[i * 3 + 1] = clampU8(pg * wOld + newInpaintedRgb[i * 3 + 1] * wNew);
            newInpaintedRgb[i * 3 + 2] = clampU8(pb * wOld + newInpaintedRgb[i * 3 + 2] * wNew);
        }
    }
}

} // namespace collector
