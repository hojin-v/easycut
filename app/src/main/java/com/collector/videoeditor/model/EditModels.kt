package com.collector.videoeditor.model

import android.net.Uri

data class VideoInfo(
    val uri: Uri,
    val filePath: String?,
    val displayName: String,
    val durationMs: Long,
    val width: Int,
    val height: Int,
    val rotation: Int,
    val fps: Float,
    val videoBitrateBps: Int,
    val audioBitrateBps: Int,
    val fileSizeBytes: Long,
    val hasAudio: Boolean,
    val videoMime: String
) {
    val displayWidth: Int get() = if (rotation == 90 || rotation == 270) height else width
    val displayHeight: Int get() = if (rotation == 90 || rotation == 270) width else height
}

/**
 * A single segment on the source video timeline [startMs, endMs).
 * When `keep = true`, it is included in the output (spliced sequentially).
 * When `keep = false`, it is discarded (skipped in preview and omitted on export).
 */
data class TimelineSegment(
    val id: Long,
    val startMs: Long,
    val endMs: Long,
    val keep: Boolean = true
) {
    val durationMs: Long get() = (endMs - startMs).coerceAtLeast(0L)
}

/**
 * Maps seamlessly between Source Timeline timestamps and Edited (kept-only spliced) Timeline timestamps.
 */
object EditedTimelineMapper {
    fun totalKeptDurationMs(segments: List<TimelineSegment>): Long =
        segments.filter { it.keep }.sumOf { it.durationMs }

    fun isInKeptSegment(segments: List<TimelineSegment>, sourceMs: Long): Boolean =
        segments.any { it.keep && sourceMs in it.startMs..it.endMs }

    fun nearestKeptSourceMs(segments: List<TimelineSegment>, sourceMs: Long): Long {
        val kept = segments.filter { it.keep }
        if (kept.isEmpty()) return sourceMs
        if (kept.any { sourceMs in it.startMs..it.endMs }) return sourceMs
        // Prefer next kept segment start; otherwise nearest boundary
        val next = kept.firstOrNull { it.startMs >= sourceMs }
        if (next != null) return next.startMs
        return kept.last().endMs.coerceAtLeast(kept.last().startMs)
    }

    fun editedToSourceMs(segments: List<TimelineSegment>, editedMs: Long): Long {
        val kept = segments.filter { it.keep }
        if (kept.isEmpty()) return editedMs.coerceAtLeast(0L)
        var remain = editedMs.coerceAtLeast(0L)
        for (seg in kept) {
            val len = seg.durationMs
            if (remain <= len) {
                return (seg.startMs + remain).coerceIn(seg.startMs, seg.endMs)
            }
            remain -= len
        }
        return kept.last().endMs
    }

    fun sourceToEditedMs(segments: List<TimelineSegment>, sourceMs: Long): Long {
        val kept = segments.filter { it.keep }
        if (kept.isEmpty()) return sourceMs.coerceAtLeast(0L)
        var acc = 0L
        for (seg in kept) {
            when {
                sourceMs < seg.startMs -> return acc
                sourceMs in seg.startMs..seg.endMs -> return acc + (sourceMs - seg.startMs)
                else -> acc += seg.durationMs
            }
        }
        return acc
    }
}

/**
 * Normalized crop rectangle in [0f..1f] display coordinates.
 */
data class CropRect(
    val left: Float = 0f,
    val top: Float = 0f,
    val right: Float = 1f,
    val bottom: Float = 1f
) {
    val width: Float get() = (right - left).coerceAtLeast(0.015f)
    val height: Float get() = (bottom - top).coerceAtLeast(0.012f)

    fun isFullFrame(): Boolean =
        left < 0.002f && top < 0.002f && right > 0.998f && bottom > 0.998f

    fun toPixelRect(videoW: Int, videoH: Int): PixelRect {
        val x = ((left * videoW).toInt() and 1.inv()).coerceIn(0, (videoW - 16).coerceAtLeast(0))
        val y = ((top * videoH).toInt() and 1.inv()).coerceIn(0, (videoH - 16).coerceAtLeast(0))
        var w = (((right * videoW).toInt() - x) and 1.inv()).coerceAtLeast(16)
        var h = (((bottom * videoH).toInt() - y) and 1.inv()).coerceAtLeast(16)
        if (x + w > videoW) w = ((videoW - x) and 1.inv()).coerceAtLeast(16)
        if (y + h > videoH) h = ((videoH - y) and 1.inv()).coerceAtLeast(16)
        return PixelRect(x, y, w, h)
    }
}

data class PixelRect(val x: Int, val y: Int, val width: Int, val height: Int)

enum class AspectRatioPreset(val label: String, val ratio: Float?) {
    FREE("자유", null),
    ORIGINAL("원본", -1f),
    R_1_1("1:1", 1f),
    R_4_3("4:3", 4f / 3f),
    R_3_4("3:4", 3f / 4f),
    R_16_9("16:9", 16f / 9f),
    R_9_16("9:16", 9f / 16f),
    R_4_5("4:5", 4f / 5f),
    R_21_9("21:9", 21f / 9f)
}

/**
 * Fast, practical native C++ fixed-region watermark masking modes (< 0.5 ms/frame on device).
 */
enum class RemovalMode(val labelKo: String, val descKo: String) {
    BLUR_COVER("블러 가리기", "지정 영역을 부드럽게 흐림 처리 (빠르고 자연스러움)"),
    MOSAIC("모자이크", "지정 영역만 깔끔하게 모자이크 처리"),
    AMBIENT_COVER("주변색 채우기", "주변 배경색으로 부드럽게 덮어쓰기"),
    SOLID_DARK("어두운 덮기", "깔끔한 어두운 단색으로 완전히 가리기")
}

data class TimeInterval(
    val startMs: Long,
    val endMs: Long
)

/**
 * Pixel-accurate fixed-position watermark silhouette extracted inside a user-defined box.
 * Restricts masking strictly to the watermark pixels (+ tiny anti-aliasing margin),
 * leaving surrounding clean background pixels inside the box 100% untouched.
 */
data class WatermarkSilhouetteMask(
    val normX: Float,
    val normY: Float,
    val normW: Float,
    val normH: Float,
    val width: Int,
    val height: Int,
    val binaryMask: ByteArray,
    val featherMask: ByteArray,
    val coverageRatio: Float
) {
    /**
     * Rotates this display-oriented silhouette mask into coded buffer coordinates matching [rotation].
     */
    fun toCodedOrientation(rotation: Int): WatermarkSilhouetteMask {
        val normRot = ((rotation % 360) + 360) % 360
        if (normRot == 0) return this
        val w = width
        val h = height
        val (nx, ny) = when (normRot) {
            90 -> Pair(normY, 1f - normX - normW)
            180 -> Pair(1f - normX - normW, 1f - normY - normH)
            270 -> Pair(1f - normY - normH, normX)
            else -> Pair(normX, normY)
        }
        val (nw, nh) = if (normRot == 90 || normRot == 270) Pair(normH, normW) else Pair(normW, normH)
        val cw = if (normRot == 90 || normRot == 270) h else w
        val ch = if (normRot == 90 || normRot == 270) w else h
        val rotBin = ByteArray(cw * ch)
        val rotFea = ByteArray(cw * ch)
        for (y in 0 until h) {
            val rowOff = y * w
            for (x in 0 until w) {
                val srcIdx = rowOff + x
                val dstIdx = when (normRot) {
                    90 -> ((w - 1 - x) * cw + y)
                    180 -> ((h - 1 - y) * cw + (w - 1 - x))
                    270 -> (x * cw + (h - 1 - y))
                    else -> srcIdx
                }
                rotBin[dstIdx] = binaryMask[srcIdx]
                rotFea[dstIdx] = featherMask[srcIdx]
            }
        }
        return WatermarkSilhouetteMask(
            normX = nx.coerceIn(0f, 0.999f),
            normY = ny.coerceIn(0f, 0.999f),
            normW = nw.coerceIn(0.001f, 1f - nx.coerceIn(0f, 0.999f)),
            normH = nh.coerceIn(0.001f, 1f - ny.coerceIn(0f, 0.999f)),
            width = cw,
            height = ch,
            binaryMask = rotBin,
            featherMask = rotFea,
            coverageRatio = coverageRatio
        )
    }

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is WatermarkSilhouetteMask) return false
        return normX == other.normX &&
            normY == other.normY &&
            normW == other.normW &&
            normH == other.normH &&
            width == other.width &&
            height == other.height &&
            coverageRatio == other.coverageRatio &&
            binaryMask.contentEquals(other.binaryMask) &&
            featherMask.contentEquals(other.featherMask)
    }

    override fun hashCode(): Int {
        var r = normX.hashCode()
        r = 31 * r + normY.hashCode()
        r = 31 * r + normW.hashCode()
        r = 31 * r + normH.hashCode()
        r = 31 * r + width
        r = 31 * r + height
        r = 31 * r + coverageRatio.hashCode()
        r = 31 * r + binaryMask.contentHashCode()
        r = 31 * r + featherMask.contentHashCode()
        return r
    }
}

/**
 * Fixed-region watermark mask definition with optional active time interval and
 * pixel-accurate silhouette mask for minimal-area removal.
 */
data class WatermarkTrack(
    val id: Long,
    val label: String,
    val normX: Float,
    val normY: Float,
    val normW: Float,
    val normH: Float,
    val activeIntervals: List<TimeInterval> = emptyList(),
    val removalMode: RemovalMode = RemovalMode.AMBIENT_COVER,
    val mosaicBlockSize: Int = 16,
    val enabled: Boolean = true,
    val useSilhouetteMask: Boolean = false,
    val silhouetteMask: WatermarkSilhouetteMask? = null,
    val isAnalyzingSilhouette: Boolean = false
) {
    /**
     * O(1) active check returning normalized top-left (x, y) if active at [timeMs].
     */
    fun positionAt(timeMs: Long): Pair<Float, Float>? {
        if (!enabled) return null
        if (activeIntervals.isNotEmpty() && activeIntervals.none { timeMs in it.startMs..it.endMs }) {
            return null
        }
        return Pair(normX, normY)
    }
}

enum class ExportCodec(val labelKo: String, val mime: String) {
    H264("H.264 (호환성 우수)", "video/avc"),
    HEVC("H.265 / HEVC (더 작은 용량)", "video/hevc")
}

data class ExportConfig(
    val losslessStreamCopy: Boolean = false, // Available when ONLY timeline cuts exist (no crop/watermark)
    val codec: ExportCodec = ExportCodec.H264,
    val matchSourceBitrate: Boolean = true,  // Strictly cap bitrate <= source * areaRatio (prevents bloat!)
    val qualityScale: Float = 1.0f,          // Preserve 100% perceptual source quality (anti-bloat cap prevents bloat!)
    val outputFileName: String = ""
)

data class ExportProgress(
    val fraction: Float = 0f,
    val stageLabel: String = "",
    val framesProcessed: Int = 0,
    val maskedFramesRun: Int = 0,
    val skippedCleanFrames: Int = 0,
    val elapsedMs: Long = 0L
)

data class ExportResult(
    val outputPath: String,
    val outputSizeBytes: Long,
    val originalSizeBytes: Long,
    val outputDurationMs: Long,
    val outputWidth: Int,
    val outputHeight: Int,
    val elapsedMs: Long,
    val usedStreamCopy: Boolean,
    val maskedFramesRun: Int,
    val skippedCleanFrames: Int
)

enum class EditorTab(val labelKo: String) {
    TIMELINE("재생 조절"),
    CROP("크기 조절"),
    WATERMARK("워터마크 가리기")
}
