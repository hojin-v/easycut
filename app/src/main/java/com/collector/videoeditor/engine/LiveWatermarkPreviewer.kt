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

        for ((track, _) in activeAtTime) {
            val sil = if (track.useSilhouetteMask) track.silhouetteMask else null
            val useNx = sil?.normX ?: track.normX
            val useNy = sil?.normY ?: track.normY
            val useNw = sil?.normW ?: track.normW
            val useNh = sil?.normH ?: track.normH

            val wmX = (useNx * previewW).roundToInt().coerceIn(0, previewW - 8)
            val wmY = (useNy * previewH).roundToInt().coerceIn(0, previewH - 8)
            val wmW = (useNw * previewW).roundToInt().coerceIn(8, previewW - wmX)
            val wmH = (useNh * previewH).roundToInt().coerceIn(8, previewH - wmY)

            val pad = max(12, (max(wmW, wmH) * 0.20f).roundToInt()).coerceAtMost(28)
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
            val lx = wmX - rx
            val ly = wmY - ry
            val xEnd = min(rw, lx + wmW)
            val yEnd = min(rh, ly + wmH)
            val effW = (xEnd - lx).coerceAtLeast(1)
            val effH = (yEnd - ly).coerceAtLeast(1)

            if (sil != null && sil.width > 0 && sil.height > 0 && sil.binaryMask.size >= sil.width * sil.height) {
                for (y in ly until yEnd) {
                    val sy = (((y - ly) + 0.5f) * sil.height / effH.toFloat()).toInt().coerceIn(0, sil.height - 1)
                    val srcRow = sy * sil.width
                    val dstRow = y * rw
                    for (x in lx until xEnd) {
                        val sx = (((x - lx) + 0.5f) * sil.width / effW.toFloat()).toInt().coerceIn(0, sil.width - 1)
                        if ((sil.binaryMask[srcRow + sx].toInt() and 0xFF) >= 128) {
                            binMask[dstRow + x] = 255.toByte()
                        }
                    }
                }
            } else {
                for (y in ly until yEnd) {
                    val rowOff = y * rw
                    for (x in lx until xEnd) {
                        binMask[rowOff + x] = 255.toByte()
                    }
                }
            }

            val featherMask = ByteArray(rw * rh)
            NativeEngine.nativeBuildFeatherMask(binMask, rw, rh, 2, featherMask)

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
