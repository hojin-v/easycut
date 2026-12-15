package com.collector.videoeditor.ui

import android.app.Application
import android.graphics.Bitmap
import android.net.Uri
import android.util.Log
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.collector.videoeditor.engine.ThumbnailStripLoader
import com.collector.videoeditor.engine.VideoExporter
import com.collector.videoeditor.engine.VideoProbe
import com.collector.videoeditor.engine.WatermarkSilhouetteExtractor
import com.collector.videoeditor.model.AspectRatioPreset
import com.collector.videoeditor.model.CropRect
import com.collector.videoeditor.model.EditedTimelineMapper
import com.collector.videoeditor.model.EditorTab
import com.collector.videoeditor.model.ExportConfig
import com.collector.videoeditor.model.ExportProgress
import com.collector.videoeditor.model.ExportResult
import com.collector.videoeditor.model.RemovalMode
import com.collector.videoeditor.model.TimeInterval
import com.collector.videoeditor.model.TimelineSegment
import com.collector.videoeditor.model.VideoInfo
import com.collector.videoeditor.model.WatermarkTrack
import com.collector.videoeditor.service.ExportJobManager
import com.collector.videoeditor.service.ExportRequest
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.concurrent.atomic.AtomicLong

private data class EditSnapshot(
    val segments: List<TimelineSegment>,
    val selectionStartMs: Long,
    val selectionEndMs: Long,
    val isDirectTrimMode: Boolean,
    val cropRect: CropRect,
    val aspectPreset: AspectRatioPreset,
    val watermarks: List<WatermarkTrack>
)

data class EditorUiState(
    val video: VideoInfo? = null,
    val isLoadingVideo: Boolean = false,
    val errorMessage: String? = null,

    val activeTab: EditorTab = EditorTab.TIMELINE,
    val playheadMs: Long = 0L,
    val isPlaying: Boolean = false,
    val thumbnails: List<Bitmap> = emptyList(),

    // Timeline Cut / Splice / Keep state
    val segments: List<TimelineSegment> = emptyList(),
    val selectionStartMs: Long = 0L,
    val selectionEndMs: Long = 0L,
    val isDirectTrimMode: Boolean = true,

    // Crop state
    val aspectPreset: AspectRatioPreset = AspectRatioPreset.ORIGINAL,
    val cropRect: CropRect = CropRect(),

    // Fast Fixed-Region Watermark Masking state (Zero AI, instant real-time preview & HW-speed export!)
    val watermarks: List<WatermarkTrack> = emptyList(),
    val selectedWatermarkId: Long? = null,
    val isDrawingWatermarkBox: Boolean = false,
    val editingWatermarkId: Long? = null,
    val manualBoxRect: CropRect = CropRect(0.76f, 0.04f, 0.96f, 0.14f),
    val liveRemovalPreviewEnabled: Boolean = true,
    val showTrackingBoxes: Boolean = true,

    // Undo / Redo
    val canUndo: Boolean = false,
    val canRedo: Boolean = false,

    // Export state
    val showSaveSheet: Boolean = false,
    val exportConfig: ExportConfig = ExportConfig(),
    val isExporting: Boolean = false,
    val exportProgress: ExportProgress = ExportProgress(),
    val exportResult: ExportResult? = null
) {
    /**
     * Effective timeline segments reflecting live yellow trim handles in direct-trim mode
     * (exact Samsung Galaxy Gallery behavior: playback, duration, and save immediately match the handles!).
     */
    val effectiveSegments: List<TimelineSegment>
        get() {
            val dur = video?.durationMs ?: return segments
            if (!isDirectTrimMode || dur <= 0L) return segments
            val selS = selectionStartMs.coerceIn(0L, dur)
            val selE = selectionEndMs.coerceIn(selS, dur)
            if (selS <= 100L && selE >= dur - 100L) return segments
            val out = ArrayList<TimelineSegment>(3)
            if (selS > 100L) out.add(TimelineSegment(-1L, 0L, selS, keep = false))
            out.add(TimelineSegment(-2L, selS, selE, keep = true))
            if (dur - selE > 100L) out.add(TimelineSegment(-3L, selE, dur, keep = false))
            return out
        }

    val totalKeptDurationMs: Long get() = EditedTimelineMapper.totalKeptDurationMs(effectiveSegments)
    val hasTimelineEdits: Boolean get() = effectiveSegments.any { !it.keep }
    val hasActiveWatermarks: Boolean get() = watermarks.any { it.enabled }
    val canStreamCopy: Boolean get() = cropRect.isFullFrame() && !hasActiveWatermarks
}

enum class MaskIntervalPreset {
    ALL,
    FROM_CURRENT,
    UNTIL_CURRENT
}

class EditorViewModel(application: Application) : AndroidViewModel(application) {
    companion object {
        private const val TAG = "EditorViewModel"
    }

    private val _uiState = MutableStateFlow(EditorUiState())
    val uiState: StateFlow<EditorUiState> = _uiState.asStateFlow()

    private val segIdGen = AtomicLong(1L)
    private val maskIdGen = AtomicLong(1L)
    private val undoStack = ArrayDeque<EditSnapshot>()
    private val redoStack = ArrayDeque<EditSnapshot>()
    private val silhouetteJobs = HashMap<Long, Job>()

    init {
        // Observe process-wide foreground service export state so re-opening app always shows live progress/result!
        viewModelScope.launch {
            ExportJobManager.state.collect { bg ->
                _uiState.update { st ->
                    st.copy(
                        isExporting = bg.isExporting,
                        exportProgress = bg.progress,
                        exportResult = bg.result ?: if (bg.isExporting) null else st.exportResult,
                        errorMessage = bg.errorMessage ?: st.errorMessage
                    )
                }
            }
        }
    }

    fun loadVideo(uri: Uri, filePathHint: String? = null) {
        viewModelScope.launch {
            _uiState.update { it.copy(isLoadingVideo = true, errorMessage = null) }
            try {
                val info = withContext(Dispatchers.IO) {
                    VideoProbe.probe(getApplication(), uri, filePathHint)
                }
                undoStack.clear()
                redoStack.clear()
                val initialSeg = TimelineSegment(
                    id = segIdGen.getAndIncrement(),
                    startMs = 0L,
                    endMs = info.durationMs,
                    keep = true
                )
                _uiState.value = EditorUiState(
                    video = info,
                    isLoadingVideo = false,
                    segments = listOf(initialSeg),
                    selectionStartMs = 0L,
                    selectionEndMs = info.durationMs,
                    isDirectTrimMode = true,
                    exportConfig = ExportConfig(losslessStreamCopy = true, matchSourceBitrate = true)
                )
                launch {
                    val thumbs = ThumbnailStripLoader.loadThumbnails(getApplication(), info, count = 12)
                    _uiState.update { it.copy(thumbnails = thumbs) }
                }
            } catch (e: Exception) {
                Log.e(TAG, "Failed to load video", e)
                _uiState.update { it.copy(isLoadingVideo = false, errorMessage = "동영상을 열 수 없습니다: ${e.message}") }
            }
        }
    }

    fun closeVideo() {
        silhouetteJobs.values.forEach { it.cancel() }
        silhouetteJobs.clear()
        _uiState.value = EditorUiState(
            isExporting = ExportJobManager.state.value.isExporting,
            exportProgress = ExportJobManager.state.value.progress
        )
    }

    /**
     * If user dragged the yellow trim handles on an untrimmed timeline and switched tabs or opened Save
     * (just like Samsung Galaxy Gallery), automatically commit [selectionStartMs..selectionEndMs] as the kept range!
     */
    /**
     * Commits live yellow trim handle bounds into concrete [segments] when transitioning to
     * Crop/Watermark/Save while keeping [isDirectTrimMode] intact so re-dragging handles later stays seamless.
     */
    private fun commitPendingTrimIfNeeded() {
        val st = _uiState.value
        val dur = st.video?.durationMs ?: return
        if (!st.isDirectTrimMode) return
        val selS = st.selectionStartMs.coerceIn(0L, dur)
        val selE = st.selectionEndMs.coerceIn(selS, dur)
        if (selE - selS < 200L) return

        val newSegs = ArrayList<TimelineSegment>(3)
        if (selS > 100L) {
            newSegs.add(TimelineSegment(segIdGen.getAndIncrement(), 0L, selS, keep = false))
        }
        newSegs.add(TimelineSegment(segIdGen.getAndIncrement(), selS, selE, keep = true))
        if (dur - selE > 100L) {
            newSegs.add(TimelineSegment(segIdGen.getAndIncrement(), selE, dur, keep = false))
        }
        val merged = mergeAdjacent(newSegs)
        val snapped = if (st.playheadMs in selS..selE) st.playheadMs else selS
        _uiState.update { it.copy(segments = merged, playheadMs = snapped) }
    }

    fun setActiveTab(tab: EditorTab) {
        val prevTab = _uiState.value.activeTab
        if (prevTab == EditorTab.TIMELINE && tab != EditorTab.TIMELINE) {
            commitPendingTrimIfNeeded()
        }
        _uiState.update { st ->
            val snappedPlayhead = if (tab != EditorTab.TIMELINE) {
                EditedTimelineMapper.nearestKeptSourceMs(st.segments, st.playheadMs)
            } else {
                st.playheadMs
            }
            st.copy(
                activeTab = tab,
                playheadMs = snappedPlayhead,
                isDrawingWatermarkBox = false,
                editingWatermarkId = null
            )
        }
    }

    fun setPlayheadMs(ms: Long) {
        _uiState.update { it.copy(playheadMs = ms) }
    }

    fun setPlaying(playing: Boolean) {
        _uiState.update { it.copy(isPlaying = playing) }
    }

    private fun pushUndo() {
        val st = _uiState.value
        undoStack.addLast(
            EditSnapshot(
                segments = st.segments,
                selectionStartMs = st.selectionStartMs,
                selectionEndMs = st.selectionEndMs,
                isDirectTrimMode = st.isDirectTrimMode,
                cropRect = st.cropRect,
                aspectPreset = st.aspectPreset,
                watermarks = st.watermarks
            )
        )
        if (undoStack.size > 25) undoStack.removeFirst()
        redoStack.clear()
        syncUndoFlags()
    }

    fun recordTrimHandleUndo() {
        pushUndo()
    }

    private fun syncUndoFlags() {
        _uiState.update { it.copy(canUndo = undoStack.isNotEmpty(), canRedo = redoStack.isNotEmpty()) }
    }

    fun undo() {
        val snap = undoStack.removeLastOrNull() ?: return
        val cur = _uiState.value
        redoStack.addLast(
            EditSnapshot(
                segments = cur.segments,
                selectionStartMs = cur.selectionStartMs,
                selectionEndMs = cur.selectionEndMs,
                isDirectTrimMode = cur.isDirectTrimMode,
                cropRect = cur.cropRect,
                aspectPreset = cur.aspectPreset,
                watermarks = cur.watermarks
            )
        )
        _uiState.update {
            it.copy(
                segments = snap.segments,
                selectionStartMs = snap.selectionStartMs,
                selectionEndMs = snap.selectionEndMs,
                isDirectTrimMode = snap.isDirectTrimMode,
                cropRect = snap.cropRect,
                aspectPreset = snap.aspectPreset,
                watermarks = snap.watermarks,
                canUndo = undoStack.isNotEmpty(),
                canRedo = redoStack.isNotEmpty()
            )
        }
    }

    fun redo() {
        val snap = redoStack.removeLastOrNull() ?: return
        val cur = _uiState.value
        undoStack.addLast(
            EditSnapshot(
                segments = cur.segments,
                selectionStartMs = cur.selectionStartMs,
                selectionEndMs = cur.selectionEndMs,
                isDirectTrimMode = cur.isDirectTrimMode,
                cropRect = cur.cropRect,
                aspectPreset = cur.aspectPreset,
                watermarks = cur.watermarks
            )
        )
        _uiState.update {
            it.copy(
                segments = snap.segments,
                selectionStartMs = snap.selectionStartMs,
                selectionEndMs = snap.selectionEndMs,
                isDirectTrimMode = snap.isDirectTrimMode,
                cropRect = snap.cropRect,
                aspectPreset = snap.aspectPreset,
                watermarks = snap.watermarks,
                canUndo = undoStack.isNotEmpty(),
                canRedo = redoStack.isNotEmpty()
            )
        }
    }

    // ==================== 1. TIMELINE CUT / SPLICE / KEEP OPERATIONS ====================

    fun updateSelectionRange(startMs: Long, endMs: Long) {
        val dur = _uiState.value.video?.durationMs ?: return
        val s = startMs.coerceIn(0L, (dur - 200L).coerceAtLeast(0L))
        val e = endMs.coerceIn((s + 200L).coerceAtMost(dur), dur)
        _uiState.update { it.copy(selectionStartMs = s, selectionEndMs = e) }
    }

    fun keepSelectedDiscardOutside() {
        val st = _uiState.value
        val dur = st.video?.durationMs ?: return
        val selS = st.selectionStartMs.coerceIn(0L, dur)
        val selE = st.selectionEndMs.coerceIn(selS, dur)
        if (selE - selS < 200L) return

        pushUndo()
        val newSegs = ArrayList<TimelineSegment>()
        if (selS > 100L) {
            newSegs.add(TimelineSegment(segIdGen.getAndIncrement(), 0L, selS, keep = false))
        }
        newSegs.add(TimelineSegment(segIdGen.getAndIncrement(), selS, selE, keep = true))
        if (dur - selE > 100L) {
            newSegs.add(TimelineSegment(segIdGen.getAndIncrement(), selE, dur, keep = false))
        }
        val merged = mergeAdjacent(newSegs)
        val snapped = if (st.playheadMs in selS..selE) st.playheadMs else selS
        _uiState.update { it.copy(segments = merged, isDirectTrimMode = true, playheadMs = snapped) }
    }

    fun cutSelectedAndSpliceRemaining() {
        val st = _uiState.value
        val dur = st.video?.durationMs ?: return
        val selS = st.selectionStartMs.coerceIn(0L, dur)
        val selE = st.selectionEndMs.coerceIn(selS, dur)
        if (selE - selS < 200L) return

        val baseSegs = st.effectiveSegments
        val split = splitSegmentsByRange(baseSegs, selS, selE, markInsideKeep = false)
        if (split.filter { it.keep }.sumOf { it.durationMs } < 200L) {
            _uiState.update { it.copy(errorMessage = "최소 1개 이상의 유지 구간이 필요합니다.") }
            return
        }

        pushUndo()
        val merged = mergeAdjacent(split)
        val nextKeepStart = EditedTimelineMapper.nearestKeptSourceMs(merged, st.playheadMs)
        _uiState.update {
            it.copy(
                segments = merged,
                isDirectTrimMode = false,
                playheadMs = if (it.playheadMs in selS..selE) nextKeepStart else it.playheadMs
            )
        }
    }

    fun addSelectedAsKeepRegion() {
        val st = _uiState.value
        val dur = st.video?.durationMs ?: return
        val selS = st.selectionStartMs.coerceIn(0L, dur)
        val selE = st.selectionEndMs.coerceIn(selS, dur)
        if (selE - selS < 200L) return

        pushUndo()
        val updated = splitSegmentsByRange(st.effectiveSegments, selS, selE, markInsideKeep = true)
        _uiState.update { it.copy(segments = mergeAdjacent(updated), isDirectTrimMode = false) }
    }

    fun splitAtPlayhead() {
        val st = _uiState.value
        val t = st.playheadMs
        val baseSegs = st.effectiveSegments.map { seg ->
            if (seg.id < 0L) seg.copy(id = segIdGen.getAndIncrement()) else seg
        }
        val target = baseSegs.firstOrNull { t > it.startMs + 150L && t < it.endMs - 150L } ?: return
        pushUndo()
        val out = ArrayList<TimelineSegment>()
        for (seg in baseSegs) {
            if (seg.id == target.id) {
                out.add(TimelineSegment(segIdGen.getAndIncrement(), seg.startMs, t, seg.keep))
                out.add(TimelineSegment(segIdGen.getAndIncrement(), t, seg.endMs, seg.keep))
            } else {
                out.add(seg)
            }
        }
        _uiState.update { it.copy(segments = out, isDirectTrimMode = false) }
    }

    fun toggleSegmentKeep(segId: Long) {
        val st = _uiState.value
        val target = st.segments.firstOrNull { it.id == segId } ?: return
        val nextKeep = !target.keep
        val candidate = st.segments.map { if (it.id == segId) it.copy(keep = nextKeep) else it }
        if (candidate.none { it.keep }) {
            _uiState.update { it.copy(errorMessage = "최소 1개 구간은 남겨야 합니다.") }
            return
        }
        pushUndo()
        _uiState.update { it.copy(segments = candidate, isDirectTrimMode = false) }
    }

    fun resetTimeline() {
        val dur = _uiState.value.video?.durationMs ?: return
        pushUndo()
        _uiState.update {
            it.copy(
                segments = listOf(TimelineSegment(segIdGen.getAndIncrement(), 0L, dur, keep = true)),
                selectionStartMs = 0L,
                selectionEndMs = dur,
                isDirectTrimMode = true
            )
        }
    }

    private fun splitSegmentsByRange(
        current: List<TimelineSegment>,
        rangeStart: Long,
        rangeEnd: Long,
        markInsideKeep: Boolean
    ): List<TimelineSegment> {
        val out = ArrayList<TimelineSegment>()
        for (seg in current) {
            if (seg.endMs <= rangeStart || seg.startMs >= rangeEnd) {
                out.add(seg)
            } else {
                if (seg.startMs < rangeStart) {
                    out.add(TimelineSegment(segIdGen.getAndIncrement(), seg.startMs, rangeStart, seg.keep))
                }
                val midStart = maxOf(seg.startMs, rangeStart)
                val midEnd = minOf(seg.endMs, rangeEnd)
                if (midEnd > midStart) {
                    out.add(TimelineSegment(segIdGen.getAndIncrement(), midStart, midEnd, markInsideKeep))
                }
                if (seg.endMs > rangeEnd) {
                    out.add(TimelineSegment(segIdGen.getAndIncrement(), rangeEnd, seg.endMs, seg.keep))
                }
            }
        }
        return out
    }

    private fun mergeAdjacent(list: List<TimelineSegment>): List<TimelineSegment> {
        if (list.size <= 1) return list
        val sorted = list.sortedBy { it.startMs }
        val out = ArrayList<TimelineSegment>()
        for (seg in sorted) {
            if (seg.durationMs < 50L) continue
            val last = out.lastOrNull()
            if (last != null && last.keep == seg.keep && kotlin.math.abs(last.endMs - seg.startMs) < 30L) {
                out[out.lastIndex] = last.copy(endMs = seg.endMs)
            } else {
                out.add(seg)
            }
        }
        return out
    }

    // ==================== 2. CROP / ASPECT RATIO OPERATIONS ====================

    fun applyAspectRatio(preset: AspectRatioPreset) {
        val video = _uiState.value.video ?: return
        pushUndo()
        val videoRatio = video.displayWidth.toFloat() / video.displayHeight.toFloat().coerceAtLeast(1f)
        val newRect = when (preset) {
            AspectRatioPreset.FREE -> _uiState.value.cropRect
            AspectRatioPreset.ORIGINAL -> CropRect(0f, 0f, 1f, 1f)
            else -> {
                val targetRatio = preset.ratio ?: videoRatio
                val normW: Float
                val normH: Float
                if (targetRatio > videoRatio) {
                    normW = 1f
                    normH = (videoRatio / targetRatio).coerceIn(0.1f, 1f)
                } else {
                    normH = 1f
                    normW = (targetRatio / videoRatio).coerceIn(0.1f, 1f)
                }
                val l = (1f - normW) / 2f
                val t = (1f - normH) / 2f
                CropRect(l, t, l + normW, t + normH)
            }
        }
        _uiState.update { it.copy(aspectPreset = preset, cropRect = newRect) }
    }

    fun updateCropRect(rect: CropRect, recordUndo: Boolean = false) {
        if (recordUndo) pushUndo()
        _uiState.update { it.copy(cropRect = rect) }
    }

    fun resetCrop() {
        pushUndo()
        _uiState.update { it.copy(cropRect = CropRect(), aspectPreset = AspectRatioPreset.ORIGINAL) }
    }

    // ==================== 3. FAST FIXED-REGION WATERMARK MASKING ====================

    fun startAddWatermarkBox() {
        _uiState.update { st ->
            val defaultBox = when (st.watermarks.size % 4) {
                0 -> CropRect(0.76f, 0.04f, 0.96f, 0.14f)
                1 -> CropRect(0.04f, 0.04f, 0.24f, 0.14f)
                2 -> CropRect(0.76f, 0.84f, 0.96f, 0.94f)
                else -> CropRect(0.04f, 0.84f, 0.24f, 0.94f)
            }
            st.copy(
                isDrawingWatermarkBox = true,
                editingWatermarkId = null,
                manualBoxRect = defaultBox,
                errorMessage = null
            )
        }
    }

    fun startEditSelectedWatermarkBox() {
        val st = _uiState.value
        val track = st.watermarks.firstOrNull { it.id == st.selectedWatermarkId } ?: st.watermarks.firstOrNull() ?: return
        _uiState.update {
            it.copy(
                isDrawingWatermarkBox = true,
                editingWatermarkId = track.id,
                manualBoxRect = CropRect(
                    left = track.normX.coerceIn(0f, 0.98f),
                    top = track.normY.coerceIn(0f, 0.98f),
                    right = (track.normX + track.normW).coerceIn(0.02f, 1f),
                    bottom = (track.normY + track.normH).coerceIn(0.02f, 1f)
                )
            )
        }
    }

    fun cancelWatermarkBox() {
        _uiState.update { it.copy(isDrawingWatermarkBox = false, editingWatermarkId = null) }
    }

    fun updateManualBoxRect(rect: CropRect) {
        _uiState.update { it.copy(manualBoxRect = rect) }
    }

    /**
     * Instant (0ms) fixed-region watermark mask commit + fast background silhouette extraction
     * (~250ms) so masking applies ONLY to the fixed-position watermark instead of the whole rectangle!
     */
    fun confirmManualWatermarkBox() {
        val st = _uiState.value
        val r = st.manualBoxRect
        val editId = st.editingWatermarkId
        val refTimeMs = st.playheadMs

        pushUndo()
        val targetId: Long
        if (editId != null) {
            targetId = editId
            _uiState.update { cur ->
                cur.copy(
                    watermarks = cur.watermarks.map { t ->
                        if (t.id == editId) {
                            t.copy(
                                normX = r.left,
                                normY = r.top,
                                normW = r.width,
                                normH = r.height,
                                silhouetteMask = null,
                                isAnalyzingSilhouette = t.useSilhouetteMask
                            )
                        } else t
                    },
                    isDrawingWatermarkBox = false,
                    editingWatermarkId = null
                )
            }
        } else {
            val newId = maskIdGen.getAndIncrement()
            targetId = newId
            val track = WatermarkTrack(
                id = newId,
                label = "영역 #${st.watermarks.size + 1}",
                normX = r.left,
                normY = r.top,
                normW = r.width,
                normH = r.height,
                activeIntervals = emptyList(), // Full video by default
                removalMode = RemovalMode.AMBIENT_COVER,
                mosaicBlockSize = 16,
                enabled = true,
                useSilhouetteMask = true,
                silhouetteMask = null,
                isAnalyzingSilhouette = true
            )
            _uiState.update { cur ->
                cur.copy(
                    watermarks = cur.watermarks + track,
                    selectedWatermarkId = newId,
                    isDrawingWatermarkBox = false,
                    editingWatermarkId = null,
                    exportConfig = cur.exportConfig.copy(losslessStreamCopy = false)
                )
            }
        }

        val updated = _uiState.value.watermarks.firstOrNull { it.id == targetId }
        if (updated != null && updated.useSilhouetteMask) {
            extractSilhouetteForTrack(targetId, refTimeMs)
        }
    }

    private fun extractSilhouetteForTrack(trackId: Long, referenceTimeMs: Long?) {
        val st = _uiState.value
        val video = st.video ?: return
        val track = st.watermarks.firstOrNull { it.id == trackId } ?: return
        val keptSegs = st.effectiveSegments

        silhouetteJobs[trackId]?.cancel()
        _uiState.update { cur ->
            cur.copy(
                watermarks = cur.watermarks.map {
                    if (it.id == trackId) it.copy(isAnalyzingSilhouette = true) else it
                }
            )
        }
        val expectedBox = QuadCoords(track.normX, track.normY, track.normW, track.normH)
        val expectedIntervals = track.activeIntervals

        silhouetteJobs[trackId] = viewModelScope.launch {
            val extracted = try {
                WatermarkSilhouetteExtractor.extract(
                    context = getApplication(),
                    video = video,
                    track = track,
                    keptSegments = keptSegs,
                    referenceTimeMs = referenceTimeMs
                )
            } catch (ce: kotlinx.coroutines.CancellationException) {
                throw ce
            } catch (e: Exception) {
                Log.w(TAG, "Background silhouette extraction failed for #$trackId: ${e.message}")
                null
            }

            _uiState.update { cur ->
                cur.copy(
                    watermarks = cur.watermarks.map { t ->
                        if (t.id == trackId &&
                            QuadCoords(t.normX, t.normY, t.normW, t.normH) == expectedBox &&
                            t.activeIntervals == expectedIntervals
                        ) {
                            t.copy(silhouetteMask = extracted, isAnalyzingSilhouette = false)
                        } else t
                    }
                )
            }
        }
    }

    private data class QuadCoords(val x: Float, val y: Float, val w: Float, val h: Float)

    fun toggleWatermarkSilhouetteMode(trackId: Long) {
        val st = _uiState.value
        val target = st.watermarks.firstOrNull { it.id == trackId } ?: return
        val nextUse = !target.useSilhouetteMask
        pushUndo()
        _uiState.update { cur ->
            cur.copy(
                watermarks = cur.watermarks.map {
                    if (it.id == trackId) {
                        it.copy(
                            useSilhouetteMask = nextUse,
                            isAnalyzingSilhouette = nextUse && it.silhouetteMask == null
                        )
                    } else it
                }
            )
        }
        if (nextUse && target.silhouetteMask == null) {
            extractSilhouetteForTrack(trackId, st.playheadMs)
        }
    }

    fun selectWatermark(trackId: Long) {
        _uiState.update { it.copy(selectedWatermarkId = trackId) }
    }

    fun updateWatermarkMode(trackId: Long, mode: RemovalMode) {
        pushUndo()
        _uiState.update { st ->
            st.copy(watermarks = st.watermarks.map { if (it.id == trackId) it.copy(removalMode = mode) else it })
        }
    }

    fun updateWatermarkMosaicSize(trackId: Long, size: Int) {
        _uiState.update { st ->
            st.copy(watermarks = st.watermarks.map { if (it.id == trackId) it.copy(mosaicBlockSize = size) else it })
        }
    }

    fun applyWatermarkIntervalPreset(trackId: Long, preset: MaskIntervalPreset) {
        val st = _uiState.value
        val dur = st.video?.durationMs ?: return
        val cur = st.playheadMs.coerceIn(0L, dur)
        val intervals = when (preset) {
            MaskIntervalPreset.ALL -> emptyList()
            MaskIntervalPreset.FROM_CURRENT -> listOf(TimeInterval(cur, dur))
            MaskIntervalPreset.UNTIL_CURRENT -> listOf(TimeInterval(0L, cur.coerceAtLeast(200L)))
        }
        pushUndo()
        _uiState.update { s ->
            s.copy(
                watermarks = s.watermarks.map {
                    if (it.id == trackId) {
                        it.copy(
                            activeIntervals = intervals,
                            silhouetteMask = null,
                            isAnalyzingSilhouette = it.useSilhouetteMask
                        )
                    } else it
                }
            )
        }
        val updated = _uiState.value.watermarks.firstOrNull { it.id == trackId }
        if (updated != null && updated.useSilhouetteMask) {
            extractSilhouetteForTrack(trackId, cur)
        }
    }

    fun toggleWatermarkEnabled(trackId: Long) {
        pushUndo()
        _uiState.update { st ->
            st.copy(watermarks = st.watermarks.map { if (it.id == trackId) it.copy(enabled = !it.enabled) else it })
        }
    }

    fun toggleLiveRemovalPreview() {
        _uiState.update { it.copy(liveRemovalPreviewEnabled = !it.liveRemovalPreviewEnabled) }
    }

    fun toggleShowTrackingBoxes() {
        _uiState.update { it.copy(showTrackingBoxes = !it.showTrackingBoxes) }
    }

    fun deleteWatermark(trackId: Long) {
        silhouetteJobs.remove(trackId)?.cancel()
        pushUndo()
        _uiState.update { st ->
            val next = st.watermarks.filterNot { it.id == trackId }
            st.copy(
                watermarks = next,
                selectedWatermarkId = next.firstOrNull()?.id
            )
        }
    }

    // ==================== 4. SMART EXPORT ====================

    fun openSaveSheet() {
        if (_uiState.value.activeTab == EditorTab.TIMELINE) {
            commitPendingTrimIfNeeded()
        }
        val st = _uiState.value
        val bg = ExportJobManager.state.value
        _uiState.update {
            it.copy(
                showSaveSheet = true,
                isExporting = bg.isExporting,
                exportProgress = bg.progress,
                exportResult = if (bg.isExporting) null else bg.result,
                exportConfig = it.exportConfig.copy(
                    losslessStreamCopy = st.canStreamCopy
                )
            )
        }
    }

    fun dismissSaveSheet() {
        // Allow hiding the dialog even while exporting in background!
        if (!ExportJobManager.state.value.isExporting) {
            ExportJobManager.clearResult()
        }
        _uiState.update { it.copy(showSaveSheet = false) }
    }

    fun updateExportConfig(config: ExportConfig) {
        _uiState.update { it.copy(exportConfig = config) }
    }

    fun startExport() {
        commitPendingTrimIfNeeded()
        val st = _uiState.value
        val video = st.video ?: return
        if (ExportJobManager.state.value.isExporting) return

        val finalConfig = st.exportConfig.copy(
            losslessStreamCopy = st.canStreamCopy && st.exportConfig.losslessStreamCopy,
            matchSourceBitrate = true,
            qualityScale = 1.0f
        )

        ExportJobManager.startExport(
            getApplication(),
            ExportRequest(
                video = video,
                segments = st.effectiveSegments,
                crop = st.cropRect,
                watermarks = st.watermarks,
                config = finalConfig
            )
        )
    }

    fun cancelExport() {
        ExportJobManager.cancelExport(getApplication())
    }

    fun clearError() {
        if (!ExportJobManager.state.value.isExporting) {
            ExportJobManager.clearResult()
        }
        _uiState.update { it.copy(errorMessage = null) }
    }

    override fun onCleared() {
        super.onCleared()
        // Intentionally do NOT cancel background foreground service export when app closes!
    }
}
