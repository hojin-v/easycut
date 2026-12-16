package com.collector.videoeditor.engine

import android.media.Image
import com.collector.videoeditor.model.RemovalMode
import com.collector.videoeditor.model.WatermarkTrack
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Shared soft rounded-rectangle SDF mask geometry used by LiveWatermarkPreviewer and WatermarkMasker
 * to match GpuVideoTranscoder's shader 1:1 (no stark rectangular corners, no distracting silhouette ghosts).
 */
object SoftWatermarkMask {
    fun computeFeatherPx(boxW: Int, boxH: Int, frameMaxDim: Int): Float {
        val minDim = min(boxW, boxH).toFloat().coerceAtLeast(2f)
        val scale = (frameMaxDim / 1920f).coerceIn(0.30f, 2.0f)
        val minF = (8f * scale).coerceAtLeast(4f)
        val maxF = (28f * scale).coerceAtLeast(10f)
        return (minDim * 0.30f).coerceIn(minF, maxF)
    }

    fun computeCornerRadiusPx(boxW: Int, boxH: Int, frameMaxDim: Int): Float {
        val minDim = min(boxW, boxH).toFloat().coerceAtLeast(2f)
        val scale = (frameMaxDim / 1920f).coerceIn(0.30f, 2.0f)
        val minR = (4f * scale).coerceAtLeast(2f)
        val maxR = (minDim * 0.45f).coerceAtLeast(minR)
        return (minDim * 0.25f).coerceIn(minR, maxR)
    }

    fun computeRoiPaddingPx(boxW: Int, boxH: Int, frameMaxDim: Int): Int {
        val minDim = min(boxW, boxH).toFloat().coerceAtLeast(2f)
        val feather = computeFeatherPx(boxW, boxH, frameMaxDim)
        val outFar = (minDim * 0.14f).coerceIn(4f, 18f) * 2.2f + 10f
        val maxPad = (120f * (frameMaxDim / 1920f).coerceIn(0.45f, 1.5f)).roundToInt().coerceAtLeast(36)
        return max(feather + 8f, outFar).roundToInt().coerceIn(20, maxPad)
    }

    fun buildSoftRoundedRectMasks(
        roiW: Int,
        roiH: Int,
        boxLeft: Int,
        boxTop: Int,
        boxW: Int,
        boxH: Int,
        frameMaxDim: Int,
        outBinaryMask: ByteArray,
        outFeatherMask: ByteArray
    ) {
        val safeW = boxW.coerceAtLeast(2)
        val safeH = boxH.coerceAtLeast(2)
        val featherPx = computeFeatherPx(safeW, safeH, frameMaxDim)
        val cornerR = computeCornerRadiusPx(safeW, safeH, frameMaxDim)

        val cx = boxLeft + safeW * 0.5f
        val cy = boxTop + safeH * 0.5f
        val innerHx = (safeW * 0.5f - cornerR).coerceAtLeast(0f)
        val innerHy = (safeH * 0.5f - cornerR).coerceAtLeast(0f)

        val xMin = (boxLeft - featherPx - 1f).toInt().coerceIn(0, roiW)
        val xMax = (boxLeft + safeW + featherPx + 2f).toInt().coerceIn(0, roiW)
        val yMin = (boxTop - featherPx - 1f).toInt().coerceIn(0, roiH)
        val yMax = (boxTop + safeH + featherPx + 2f).toInt().coerceIn(0, roiH)

        for (y in yMin until yMax) {
            val py = y + 0.5f
            val qy = abs(py - cy) - innerHy
            val oy = max(qy, 0f)
            val rowOff = y * roiW
            for (x in xMin until xMax) {
                val px = x + 0.5f
                val qx = abs(px - cx) - innerHx
                val ox = max(qx, 0f)
                val sdf = hypot(ox, oy) + min(max(qx, qy), 0f) - cornerR
                if (sdf <= 0f) {
                    outBinaryMask[rowOff + x] = 255.toByte()
                    outFeatherMask[rowOff + x] = 255.toByte()
                } else if (sdf < featherPx) {
                    val t = (1f - sdf / featherPx).coerceIn(0f, 1f)
                    // Quintic smootherstep (C2-continuous: zero crease at both inner & outer borders)
                    val alpha = t * t * t * (t * (t * 6f - 15f) + 10f)
                    outFeatherMask[rowOff + x] = (alpha * 255f).roundToInt().coerceIn(0, 255).toByte()
                }
            }
        }
    }
}

/**
 * Ultra-fast, zero-AI native C++ YUV420 fixed-region watermark masker.
 * Touches ONLY the masked ROI pixels on active frames (< 0.5 ms/frame),
 * enabling full hardware-codec export speed on mobile devices!
 */
class WatermarkMasker(
    private val tracks: List<WatermarkTrack>,
    private val frameW: Int,
    private val frameH: Int
) {
    var maskedFramesRun: Int = 0
        private set
    var skippedCleanFrames: Int = 0
        private set

    private data class CachedRoi(
        val roiX: Int,
        val roiY: Int,
        val roiW: Int,
        val roiH: Int,
        val binaryMask: ByteArray,
        val featherMask: ByteArray,
        val roiRgb: ByteArray
    )

    private val roiCache = HashMap<Long, CachedRoi>()

    private fun getRoi(track: WatermarkTrack): CachedRoi = roiCache.getOrPut(track.id) {
        val wmX = (track.normX * frameW).roundToInt().coerceIn(0, (frameW - 8).coerceAtLeast(0))
        val wmY = (track.normY * frameH).roundToInt().coerceIn(0, (frameH - 8).coerceAtLeast(0))
        val wmW = (track.normW * frameW).roundToInt().coerceIn(8, (frameW - wmX).coerceAtLeast(8))
        val wmH = (track.normH * frameH).roundToInt().coerceIn(8, (frameH - wmY).coerceAtLeast(8))

        val frameMaxDim = max(frameW, frameH).coerceAtLeast(1)
        val pad = SoftWatermarkMask.computeRoiPaddingPx(wmW, wmH, frameMaxDim)
        val rx = ((wmX - pad).coerceAtLeast(0)) and 1.inv()
        val ry = ((wmY - pad).coerceAtLeast(0)) and 1.inv()
        val rRight = min(frameW, wmX + wmW + pad)
        val rBot = min(frameH, wmY + wmH + pad)
        val rw = ((rRight - rx) and 1.inv()).coerceAtLeast(16)
        val rh = ((rBot - ry) and 1.inv()).coerceAtLeast(16)

        val binMask = ByteArray(rw * rh)
        val featherMask = ByteArray(rw * rh)
        val lx = (wmX - rx).coerceIn(0, rw - 1)
        val ly = (wmY - ry).coerceIn(0, rh - 1)
        val effW = min(wmW, rw - lx).coerceAtLeast(2)
        val effH = min(wmH, rh - ly).coerceAtLeast(2)

        SoftWatermarkMask.buildSoftRoundedRectMasks(
            roiW = rw,
            roiH = rh,
            boxLeft = lx,
            boxTop = ly,
            boxW = effW,
            boxH = effH,
            frameMaxDim = frameMaxDim,
            outBinaryMask = binMask,
            outFeatherMask = featherMask
        )

        CachedRoi(rx, ry, rw, rh, binMask, featherMask, ByteArray(rw * rh * 3))
    }

    /**
     * Applies all active fixed-region masks directly onto the decoded YUV420 hardware [image] in-place.
     */
    fun processYuvFrameInPlace(image: Image, timeMs: Long) {
        var anyActive = false
        val yPlane = image.planes[0]
        val uPlane = image.planes[1]
        val vPlane = image.planes[2]

        for (track in tracks) {
            if (track.positionAt(timeMs) == null) continue
            anyActive = true

            val roi = getRoi(track)
            NativeEngine.nativeExtractYuvRoiToRgb24(
                yPlane.buffer, uPlane.buffer, vPlane.buffer,
                image.width, image.height,
                yPlane.rowStride, uPlane.rowStride, vPlane.rowStride,
                uPlane.pixelStride, vPlane.pixelStride,
                roi.roiX, roi.roiY, roi.roiW, roi.roiH,
                roi.roiRgb
            )

            when (track.removalMode) {
                RemovalMode.BLUR_COVER -> {
                    NativeEngine.nativeApplyEraseCover(
                        roi.roiRgb, roi.binaryMask, roi.featherMask,
                        roi.roiW, roi.roiH, 2, 0, 0, 0
                    )
                }
                RemovalMode.AMBIENT_COVER -> {
                    NativeEngine.nativeApplyEraseCover(
                        roi.roiRgb, roi.binaryMask, roi.featherMask,
                        roi.roiW, roi.roiH, 0, 0, 0, 0
                    )
                }
                RemovalMode.SOLID_DARK -> {
                    NativeEngine.nativeApplyEraseCover(
                        roi.roiRgb, roi.binaryMask, roi.featherMask,
                        roi.roiW, roi.roiH, 1, 18, 18, 22
                    )
                }
                RemovalMode.MOSAIC -> {
                    NativeEngine.nativeApplyMosaic(
                        roi.roiRgb, roi.binaryMask, roi.featherMask,
                        roi.roiW, roi.roiH, track.mosaicBlockSize
                    )
                }
            }

            NativeEngine.nativeWriteRgb24RoiToYuv(
                yPlane.buffer, uPlane.buffer, vPlane.buffer,
                image.width, image.height,
                yPlane.rowStride, uPlane.rowStride, vPlane.rowStride,
                uPlane.pixelStride, vPlane.pixelStride,
                roi.roiX, roi.roiY, roi.roiW, roi.roiH,
                roi.roiRgb,
                roi.featherMask
            )
        }

        if (anyActive) maskedFramesRun++ else skippedCleanFrames++
    }
}
