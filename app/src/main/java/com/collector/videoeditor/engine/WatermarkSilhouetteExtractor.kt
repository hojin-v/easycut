package com.collector.videoeditor.engine

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Rect
import android.media.Image
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaCodecList
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaMetadataRetriever
import android.util.Log
import com.collector.videoeditor.model.TimelineSegment
import com.collector.videoeditor.model.VideoInfo
import com.collector.videoeditor.model.WatermarkSilhouetteMask
import com.collector.videoeditor.model.WatermarkTrack
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.File
import kotlin.coroutines.coroutineContext
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Fast, zero-HW-contention fixed-position watermark silhouette extractor.
 *
 * Samples up to 12 frames across the watermark's active range (with frame 0 anchored at the user's
 * reference playhead so partial-duration watermarks are never missed), extracts ONLY the compact
 * ROI patch in display orientation, and runs native C++ temporal persistent-gradient + variance
 * refinement (`nativeRefineWatermarkMask`) to produce a tight pixel-accurate silhouette mask.
 *
 * Typically completes in ~180-350ms without competing with ExoPlayer's hardware video decoder.
 */
object WatermarkSilhouetteExtractor {
    private const val TAG = "WmSilhouetteExtractor"
    private const val MAX_WORK_DIM = 256
    private const val TARGET_SAMPLES = 12
    private val decodeMutex = Mutex()

    suspend fun extract(
        context: Context,
        video: VideoInfo,
        track: WatermarkTrack,
        keptSegments: List<TimelineSegment> = emptyList(),
        referenceTimeMs: Long? = null
    ): WatermarkSilhouetteMask? = withContext(Dispatchers.IO) {
        val dispW = video.displayWidth.coerceAtLeast(16)
        val dispH = video.displayHeight.coerceAtLeast(16)

        val boxX0 = (track.normX * dispW).roundToInt().coerceIn(0, dispW - 8)
        val boxY0 = (track.normY * dispH).roundToInt().coerceIn(0, dispH - 8)
        val boxW = (track.normW * dispW).roundToInt().coerceIn(8, dispW - boxX0)
        val boxH = (track.normH * dispH).roundToInt().coerceIn(8, dispH - boxY0)

        // Include clean exterior ring around the box so C++ can measure exterior background variance
        val pad = max(16, (max(boxW, boxH) * 0.18f).roundToInt()).coerceAtMost(48)
        val roiX0 = (boxX0 - pad).coerceAtLeast(0)
        val roiY0 = (boxY0 - pad).coerceAtLeast(0)
        val roiX1 = (boxX0 + boxW + pad).coerceAtMost(dispW)
        val roiY1 = (boxY0 + boxH + pad).coerceAtMost(dispH)
        val fullRoiW = (roiX1 - roiX0).coerceAtLeast(16)
        val fullRoiH = (roiY1 - roiY0).coerceAtLeast(16)

        val scale = if (max(fullRoiW, fullRoiH) > MAX_WORK_DIM) {
            MAX_WORK_DIM.toFloat() / max(fullRoiW, fullRoiH).toFloat()
        } else 1f
        val workW = (fullRoiW * scale).roundToInt().coerceIn(16, MAX_WORK_DIM)
        val workH = (fullRoiH * scale).roundToInt().coerceIn(16, MAX_WORK_DIM)

        val bx = ((boxX0 - roiX0) * workW.toFloat() / fullRoiW).roundToInt().coerceIn(0, workW - 2)
        val by = ((boxY0 - roiY0) * workH.toFloat() / fullRoiH).roundToInt().coerceIn(0, workH - 2)
        val bw = (boxW * workW.toFloat() / fullRoiW).roundToInt().coerceIn(2, workW - bx)
        val bh = (boxH * workH.toFloat() / fullRoiH).roundToInt().coerceIn(2, workH - by)

        val sampleTimesUs = buildSampleTimestampsUs(video.durationMs, track, keptSegments, referenceTimeMs)
        if (sampleTimesUs.isEmpty()) return@withContext null

        val patches = decodeMutex.withLock {
            val swPatches = try {
                decodeRoiPatchesWithSoftwareCodec(
                    context = context,
                    video = video,
                    targetsUs = sampleTimesUs,
                    roiX0 = roiX0,
                    roiY0 = roiY0,
                    fullRoiW = fullRoiW,
                    fullRoiH = fullRoiH,
                    workW = workW,
                    workH = workH
                )
            } catch (ce: kotlinx.coroutines.CancellationException) {
                throw ce
            } catch (e: Exception) {
                Log.w(TAG, "SW codec ROI sampling fallback: ${e.message}")
                null
            }

            if (swPatches != null && swPatches.size >= 3) {
                swPatches
            } else {
                decodeRoiPatchesWithRetriever(
                    context = context,
                    video = video,
                    targetsUs = sampleTimesUs,
                    roiX0 = roiX0,
                    roiY0 = roiY0,
                    fullRoiW = fullRoiW,
                    fullRoiH = fullRoiH,
                    workW = workW,
                    workH = workH
                )
            }
        }

        if (patches.size < 3) {
            Log.w(TAG, "Too few sampled frames (${patches.size}) for silhouette extraction; using box fallback")
            return@withContext null
        }

        val frameBytes = workW * workH * 3
        val packed = ByteArray(patches.size * frameBytes)
        for (i in patches.indices) {
            System.arraycopy(patches[i], 0, packed, i * frameBytes, frameBytes)
        }

        val binMask = ByteArray(workW * workH)
        val feaMask = ByteArray(workW * workH)
        // Small safety dilation (~2px at analysis scale) covers anti-aliasing & drop shadows without bloating area
        val dilatePx = if (max(workW, workH) >= 160) 2 else 1

        NativeEngine.nativeRefineWatermarkMask(
            packedRgbFrames = packed,
            numFrames = patches.size,
            roiW = workW,
            roiH = workH,
            bx = bx,
            by = by,
            bw = bw,
            bh = bh,
            dilatePx = dilatePx,
            outBinaryMask = binMask,
            outFeatherMask = feaMask
        )

        // Compute coverage within user's box & tight-crop mask to active silhouette + feather bounds
        var maskedInBox = 0
        val boxArea = (bw * bh).coerceAtLeast(1)
        for (y in by until min(workH, by + bh)) {
            val rowOff = y * workW
            for (x in bx until min(workW, bx + bw)) {
                if ((binMask[rowOff + x].toInt() and 0xFF) >= 128) maskedInBox++
            }
        }
        val coverage = (maskedInBox.toFloat() / boxArea.toFloat()).coerceIn(0f, 1f)

        var minX = workW
        var minY = workH
        var maxX = -1
        var maxY = -1
        for (y in 0 until workH) {
            val rowOff = y * workW
            for (x in 0 until workW) {
                val idx = rowOff + x
                if ((binMask[idx].toInt() and 0xFF) >= 128 || (feaMask[idx].toInt() and 0xFF) > 0) {
                    if (x < minX) minX = x
                    if (x > maxX) maxX = x
                    if (y < minY) minY = y
                    if (y > maxY) maxY = y
                }
            }
        }
        if (maxX < minX || maxY < minY) return@withContext null

        // Leave 2px clean border around tight crop so bilinear GPU atlas sampling fades cleanly to 0 at edges
        val cropX0 = (minX - 2).coerceAtLeast(0)
        val cropY0 = (minY - 2).coerceAtLeast(0)
        val cropX1 = (maxX + 3).coerceAtMost(workW)
        val cropY1 = (maxY + 3).coerceAtMost(workH)
        val cropW = (cropX1 - cropX0).coerceAtLeast(4)
        val cropH = (cropY1 - cropY0).coerceAtLeast(4)

        val cropBin = ByteArray(cropW * cropH)
        val cropFea = ByteArray(cropW * cropH)
        for (y in 0 until cropH) {
            val srcOff = (cropY0 + y) * workW + cropX0
            val dstOff = y * cropW
            System.arraycopy(binMask, srcOff, cropBin, dstOff, cropW)
            System.arraycopy(feaMask, srcOff, cropFea, dstOff, cropW)
        }

        val normX = ((roiX0 + cropX0 * fullRoiW.toFloat() / workW) / dispW.toFloat()).coerceIn(0f, 0.998f)
        val normY = ((roiY0 + cropY0 * fullRoiH.toFloat() / workH) / dispH.toFloat()).coerceIn(0f, 0.998f)
        val normRight = ((roiX0 + cropX1 * fullRoiW.toFloat() / workW) / dispW.toFloat()).coerceIn(normX + 0.002f, 1f)
        val normBot = ((roiY0 + cropY1 * fullRoiH.toFloat() / workH) / dispH.toFloat()).coerceIn(normY + 0.002f, 1f)

        Log.i(
            TAG,
            "Extracted silhouette for track #${track.id}: ${cropW}x${cropH} from ${patches.size} frames, " +
                "coverage=${(coverage * 100f).roundToInt()}% of box"
        )

        WatermarkSilhouetteMask(
            normX = normX,
            normY = normY,
            normW = normRight - normX,
            normH = normBot - normY,
            width = cropW,
            height = cropH,
            binaryMask = cropBin,
            featherMask = cropFea,
            coverageRatio = coverage
        )
    }

    internal fun buildSampleTimestampsUs(
        durationMs: Long,
        track: WatermarkTrack,
        keptSegments: List<TimelineSegment>,
        referenceTimeMs: Long?
    ): LongArray {
        val dur = durationMs.coerceAtLeast(100L)
        // Determine active intervals intersected with kept timeline segments
        val baseRanges = if (keptSegments.any { it.keep }) {
            keptSegments.filter { it.keep && it.durationMs >= 50L }.map { it.startMs to it.endMs }
        } else {
            listOf(0L to dur)
        }
        val ranges = if (track.activeIntervals.isEmpty()) {
            baseRanges
        } else {
            val out = ArrayList<Pair<Long, Long>>()
            for ((ks, ke) in baseRanges) {
                for (iv in track.activeIntervals) {
                    val s = max(ks, iv.startMs)
                    val e = min(ke, iv.endMs)
                    if (e - s >= 50L) out.add(s to e)
                }
            }
            if (out.isEmpty()) track.activeIntervals.map { it.startMs to it.endMs } else out
        }

        val totalSpan = ranges.sumOf { (s, e) -> (e - s).coerceAtLeast(0L) }.coerceAtLeast(1L)
        val result = ArrayList<Long>(TARGET_SAMPLES)

        // Frame 0: user's reference timestamp (if inside an active range) so partial watermarks always anchor cleanly!
        val refMs = referenceTimeMs?.coerceIn(0L, dur)
        if (refMs != null && ranges.any { (s, e) -> refMs in s..e }) {
            result.add(refMs * 1000L)
        }

        val remaining = (TARGET_SAMPLES - result.size).coerceAtLeast(1)
        for (i in 0 until remaining) {
            val offset = ((totalSpan * (i + 0.5)) / remaining).toLong()
            var acc = 0L
            var chosenMs = ranges.first().first
            for ((s, e) in ranges) {
                val len = (e - s).coerceAtLeast(0L)
                if (offset <= acc + len) {
                    chosenMs = (s + (offset - acc)).coerceIn(0L, dur)
                    break
                }
                acc += len
                chosenMs = e.coerceIn(0L, dur)
            }
            val tsUs = chosenMs * 1000L
            if (result.none { kotlin.math.abs(it - tsUs) < 120_000L }) {
                result.add(tsUs)
            }
        }
        return result.toLongArray()
    }

    private fun findSoftwareDecoderName(mime: String): String? {
        return try {
            MediaCodecList(MediaCodecList.ALL_CODECS).codecInfos.firstOrNull { info ->
                !info.isEncoder &&
                    info.supportedTypes.any { it.equals(mime, ignoreCase = true) } &&
                    (info.name.startsWith("c2.android.", ignoreCase = true) ||
                        info.name.startsWith("OMX.google.", ignoreCase = true))
            }?.name
        } catch (_: Exception) {
            null
        }
    }

    private suspend fun decodeRoiPatchesWithSoftwareCodec(
        context: Context,
        video: VideoInfo,
        targetsUs: LongArray,
        roiX0: Int,
        roiY0: Int,
        fullRoiW: Int,
        fullRoiH: Int,
        workW: Int,
        workH: Int
    ): List<ByteArray>? {
        val extractor = MediaExtractor()
        var decoder: MediaCodec? = null
        try {
            if (video.filePath != null && File(video.filePath).canRead()) {
                extractor.setDataSource(video.filePath)
            } else {
                extractor.setDataSource(context, video.uri, null)
            }
            var vIdx = -1
            var fmt: MediaFormat? = null
            for (i in 0 until extractor.trackCount) {
                val f = extractor.getTrackFormat(i)
                val m = f.getString(MediaFormat.KEY_MIME) ?: continue
                if (m.startsWith("video/")) {
                    vIdx = i
                    fmt = f
                    break
                }
            }
            if (vIdx < 0 || fmt == null) return null
            extractor.selectTrack(vIdx)

            val mime = fmt.getString(MediaFormat.KEY_MIME) ?: return null
            val swName = findSoftwareDecoderName(mime) ?: return null
            fmt.setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible)
            decoder = MediaCodec.createByCodecName(swName).apply {
                configure(fmt, null, null, 0)
                start()
            }

            val patches = ArrayList<ByteArray>(targetsUs.size)
            val seenPtsUs = HashSet<Long>()
            val outInfo = MediaCodec.BufferInfo()

            for (idx in targetsUs.indices) {
                coroutineContext.ensureActive()
                val targetUs = targetsUs[idx]
                val decoded = decodeSingleFrameRoi(
                    extractor = extractor,
                    decoder = decoder,
                    targetUs = targetUs,
                    roiX0 = roiX0,
                    roiY0 = roiY0,
                    fullRoiW = fullRoiW,
                    fullRoiH = fullRoiH,
                    workW = workW,
                    workH = workH,
                    rotation = video.rotation,
                    outInfo = outInfo
                )
                if (decoded != null) {
                    // Deduplicate identical keyframes so temporal statistics see genuinely distinct frames!
                    if (seenPtsUs.add(decoded.first / 50_000L)) {
                        patches.add(decoded.second)
                    }
                }
            }
            return patches
        } finally {
            try { decoder?.stop() } catch (_: Exception) {}
            try { decoder?.release() } catch (_: Exception) {}
            try { extractor.release() } catch (_: Exception) {}
        }
    }

    private fun decodeSingleFrameRoi(
        extractor: MediaExtractor,
        decoder: MediaCodec,
        targetUs: Long,
        roiX0: Int,
        roiY0: Int,
        fullRoiW: Int,
        fullRoiH: Int,
        workW: Int,
        workH: Int,
        rotation: Int,
        outInfo: MediaCodec.BufferInfo
    ): Pair<Long, ByteArray>? {
        decoder.flush()
        extractor.seekTo(targetUs, MediaExtractor.SEEK_TO_CLOSEST_SYNC)
        val deadline = System.currentTimeMillis() + 500L
        var inputDone = false
        var fed = 0

        while (System.currentTimeMillis() < deadline) {
            if (!inputDone && fed < 12) {
                val inIdx = decoder.dequeueInputBuffer(5_000L)
                if (inIdx >= 0) {
                    val buf = decoder.getInputBuffer(inIdx)
                    val sz = if (buf != null) extractor.readSampleData(buf, 0) else -1
                    val pts = extractor.sampleTime
                    if (sz < 0) {
                        decoder.queueInputBuffer(inIdx, 0, 0, 0L, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                        inputDone = true
                    } else {
                        decoder.queueInputBuffer(inIdx, 0, sz, pts, 0)
                        extractor.advance()
                        fed++
                    }
                }
            }
            val outIdx = decoder.dequeueOutputBuffer(outInfo, 5_000L)
            if (outIdx >= 0) {
                val isEos = (outInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0
                if (!isEos && outInfo.size > 0) {
                    val img = decoder.getOutputImage(outIdx)
                    val rgb = img?.let {
                        val r = extractDisplayOrientedYuvRoiToRgb24(
                            it, roiX0, roiY0, fullRoiW, fullRoiH, workW, workH, rotation
                        )
                        it.close()
                        r
                    }
                    decoder.releaseOutputBuffer(outIdx, false)
                    if (rgb != null) return Pair(outInfo.presentationTimeUs, rgb)
                } else {
                    decoder.releaseOutputBuffer(outIdx, false)
                }
                if (isEos) return null
            }
        }
        return null
    }

    /**
     * Extracts ONLY the compact display-oriented ROI (`workW x workH`) directly from a coded YUV420 Image.
     * Applies exact BT.709 limited->full RGB conversion and handles 0/90/180/270 video rotation cleanly.
     */
    private fun extractDisplayOrientedYuvRoiToRgb24(
        image: Image,
        roiX0: Int,
        roiY0: Int,
        fullRoiW: Int,
        fullRoiH: Int,
        workW: Int,
        workH: Int,
        rotation: Int
    ): ByteArray {
        val srcW = image.width
        val srcH = image.height
        val yPlane = image.planes[0]
        val uPlane = image.planes[1]
        val vPlane = image.planes[2]
        val yBuf = yPlane.buffer
        val uBuf = uPlane.buffer
        val vBuf = vPlane.buffer
        val yStride = yPlane.rowStride
        val uStride = uPlane.rowStride
        val vStride = vPlane.rowStride
        val uPix = uPlane.pixelStride
        val vPix = vPlane.pixelStride

        val normRot = ((rotation % 360) + 360) % 360
        val dispW = if (normRot == 90 || normRot == 270) srcH else srcW
        val dispH = if (normRot == 90 || normRot == 270) srcW else srcH

        val out = ByteArray(workW * workH * 3)
        val yCap = yBuf.capacity()
        val uCap = uBuf.capacity()
        val vCap = vBuf.capacity()

        for (wy in 0 until workH) {
            val dy = (roiY0 + ((wy + 0.5f) * fullRoiH / workH)).toInt().coerceIn(0, dispH - 1)
            val dstRow = wy * workW * 3
            for (wx in 0 until workW) {
                val dx = (roiX0 + ((wx + 0.5f) * fullRoiW / workW)).toInt().coerceIn(0, dispW - 1)
                val sx: Int
                val sy: Int
                when (normRot) {
                    90 -> {
                        sx = dy.coerceIn(0, srcW - 1)
                        sy = (srcH - 1 - dx).coerceIn(0, srcH - 1)
                    }
                    180 -> {
                        sx = (srcW - 1 - dx).coerceIn(0, srcW - 1)
                        sy = (srcH - 1 - dy).coerceIn(0, srcH - 1)
                    }
                    270 -> {
                        sx = (srcW - 1 - dy).coerceIn(0, srcW - 1)
                        sy = dx.coerceIn(0, srcH - 1)
                    }
                    else -> {
                        sx = dx.coerceIn(0, srcW - 1)
                        sy = dy.coerceIn(0, srcH - 1)
                    }
                }
                val yIdx = sy * yStride + sx
                val uvIdxU = (sy shr 1) * uStride + (sx shr 1) * uPix
                val uvIdxV = (sy shr 1) * vStride + (sx shr 1) * vPix
                val yVal = if (yIdx in 0 until yCap) ((yBuf.get(yIdx).toInt() and 0xFF) - 16).coerceAtLeast(0) else 0
                val uVal = if (uvIdxU in 0 until uCap) (uBuf.get(uvIdxU).toInt() and 0xFF) - 128 else 0
                val vVal = if (uvIdxV in 0 until vCap) (vBuf.get(uvIdxV).toInt() and 0xFF) - 128 else 0

                val c = 1192 * yVal
                val r = ((c + 1836 * vVal + 512) shr 10).coerceIn(0, 255)
                val g = ((c - 218 * uVal - 546 * vVal + 512) shr 10).coerceIn(0, 255)
                val b = ((c + 2163 * uVal + 512) shr 10).coerceIn(0, 255)

                val p = dstRow + wx * 3
                out[p + 0] = r.toByte()
                out[p + 1] = g.toByte()
                out[p + 2] = b.toByte()
            }
        }
        return out
    }

    private suspend fun decodeRoiPatchesWithRetriever(
        context: Context,
        video: VideoInfo,
        targetsUs: LongArray,
        roiX0: Int,
        roiY0: Int,
        fullRoiW: Int,
        fullRoiH: Int,
        workW: Int,
        workH: Int
    ): List<ByteArray> {
        val patches = ArrayList<ByteArray>(targetsUs.size)
        val retriever = MediaMetadataRetriever()
        val cropBmp = Bitmap.createBitmap(workW, workH, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(cropBmp)
        val paint = Paint(Paint.FILTER_BITMAP_FLAG)
        val dstRect = Rect(0, 0, workW, workH)
        try {
            if (video.filePath != null && File(video.filePath).canRead()) {
                retriever.setDataSource(video.filePath)
            } else {
                retriever.setDataSource(context, video.uri)
            }
            val dispW = video.displayWidth.coerceAtLeast(1)
            val dispH = video.displayHeight.coerceAtLeast(1)
            for (i in targetsUs.indices) {
                coroutineContext.ensureActive()
                val opt = if (i == 0) MediaMetadataRetriever.OPTION_CLOSEST else MediaMetadataRetriever.OPTION_CLOSEST_SYNC
                val frame = try {
                    retriever.getFrameAtTime(targetsUs[i], opt)
                } catch (_: Exception) {
                    null
                } ?: continue
                try {
                    val sx0 = (roiX0 * frame.width.toFloat() / dispW).roundToInt().coerceIn(0, frame.width - 1)
                    val sy0 = (roiY0 * frame.height.toFloat() / dispH).roundToInt().coerceIn(0, frame.height - 1)
                    val sx1 = ((roiX0 + fullRoiW) * frame.width.toFloat() / dispW).roundToInt().coerceIn(sx0 + 1, frame.width)
                    val sy1 = ((roiY0 + fullRoiH) * frame.height.toFloat() / dispH).roundToInt().coerceIn(sy0 + 1, frame.height)
                    canvas.drawBitmap(frame, Rect(sx0, sy0, sx1, sy1), dstRect, paint)
                    val rgb = ByteArray(workW * workH * 3)
                    NativeEngine.nativeBitmapToRgb24(cropBmp, rgb)
                    patches.add(rgb)
                } finally {
                    frame.recycle()
                }
            }
        } catch (e: Exception) {
            Log.w(TAG, "Retriever ROI fallback error: ${e.message}")
        } finally {
            try { retriever.release() } catch (_: Exception) {}
            try { cropBmp.recycle() } catch (_: Exception) {}
        }
        return patches
    }
}
