package com.collector.videoeditor.engine

import android.graphics.Bitmap
import android.graphics.Color
import android.view.TextureView
import com.collector.videoeditor.model.RemovalMode
import com.collector.videoeditor.model.WatermarkTrack
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Real-time (~25-30fps) live playback fixed-region watermark masking preview engine.
 * Captures a compact frame snapshot from TextureView, runs fast native C++ blur/mosaic/cover
 * ONLY on active fixed ROIs (< 1ms per frame!), and writes ONLY the masked pixels into a
 * transparent overlay Bitmap so the live 1080p hardware TextureView remains 100% crisp.
 */
class LiveWatermarkPreviewer(
    private val previewW: Int = 512,
    private val previewH: Int = 288
) {
    private val snapBitmap: Bitmap = Bitmap.createBitmap(previewW, previewH, Bitmap.Config.ARGB_8888)
    private val fullRgb: ByteArray = ByteArray(previewW * previewH * 3)

    private val overlayA: Bitmap = Bitmap.createBitmap(previewW, previewH, Bitmap.Config.ARGB_8888)
    private val overlayB: Bitmap = Bitmap.createBitmap(previewW, previewH, Bitmap.Config.ARGB_8888)
    private var toggle = false

    fun renderLiveOverlay(
        textureView: TextureView,
        tracks: List<WatermarkTrack>,
        timeMs: Long
    ): Bitmap? {
        if (!textureView.isAvailable) return null
        val activeAtTime = tracks.mapNotNull { t ->
            t.positionAt(timeMs)?.let { pos -> Pair(t, pos) }
        }
        if (activeAtTime.isEmpty()) return null

        val captured = try {
            textureView.getBitmap(snapBitmap)
        } catch (_: Exception) {
            null
        } ?: return null

        NativeEngine.nativeBitmapToRgb24(captured, fullRgb)

        toggle = !toggle
        val outOverlay = if (toggle) overlayA else overlayB
        outOverlay.eraseColor(Color.TRANSPARENT)

        val frameMaxDim = max(previewW, previewH).coerceAtLeast(1)
        for ((track, _) in activeAtTime) {
            val wmX = (track.normX * previewW).roundToInt().coerceIn(0, previewW - 8)
            val wmY = (track.normY * previewH).roundToInt().coerceIn(0, previewH - 8)
            val wmW = (track.normW * previewW).roundToInt().coerceIn(8, previewW - wmX)
            val wmH = (track.normH * previewH).roundToInt().coerceIn(8, previewH - wmY)

            val pad = SoftWatermarkMask.computeRoiPaddingPx(wmW, wmH, frameMaxDim)
            val rx = (wmX - pad).coerceAtLeast(0)
            val ry = (wmY - pad).coerceAtLeast(0)
            val rRight = (wmX + wmW + pad).coerceAtMost(previewW)
            val rBot = (wmY + wmH + pad).coerceAtMost(previewH)
            val rw = (rRight - rx).coerceAtLeast(16)
            val rh = (rBot - ry).coerceAtLeast(16)

            val roiRgb = ByteArray(rw * rh * 3)
            for (y in 0 until rh) {
                val srcOff = ((ry + y) * previewW + rx) * 3
                System.arraycopy(fullRgb, srcOff, roiRgb, y * rw * 3, rw * 3)
            }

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

            when (track.removalMode) {
                RemovalMode.BLUR_COVER -> {
                    NativeEngine.nativeApplyEraseCover(roiRgb, binMask, featherMask, rw, rh, 2, 0, 0, 0)
                }
                RemovalMode.AMBIENT_COVER -> {
                    NativeEngine.nativeApplyEraseCover(roiRgb, binMask, featherMask, rw, rh, 0, 0, 0, 0)
                }
                RemovalMode.SOLID_DARK -> {
                    NativeEngine.nativeApplyEraseCover(roiRgb, binMask, featherMask, rw, rh, 1, 18, 18, 22)
                }
                RemovalMode.MOSAIC -> {
                    val scaledBlock = (track.mosaicBlockSize * previewW / 1920f).roundToInt().coerceIn(4, 16)
                    NativeEngine.nativeApplyMosaic(roiRgb, binMask, featherMask, rw, rh, scaledBlock)
                }
            }

            NativeEngine.nativeBlitMaskedRoiToOverlay(outOverlay, rx, ry, rw, rh, roiRgb, featherMask)
        }

        return outOverlay
    }

    fun release() {
        try { snapBitmap.recycle() } catch (_: Exception) {}
        try { overlayA.recycle() } catch (_: Exception) {}
        try { overlayB.recycle() } catch (_: Exception) {}
    }
}
