package com.collector.videoeditor.ui

import android.graphics.Bitmap
import android.os.Handler
import android.os.Looper
import android.view.TextureView
import android.view.ViewGroup
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.spring
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.ArrowBack
import androidx.compose.material.icons.automirrored.rounded.Redo
import androidx.compose.material.icons.automirrored.rounded.Undo
import androidx.compose.material.icons.rounded.AutoFixHigh
import androidx.compose.material.icons.rounded.ContentCut
import androidx.compose.material.icons.rounded.Crop
import androidx.compose.material.icons.rounded.Pause
import androidx.compose.material.icons.rounded.PlayArrow
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.TransformOrigin
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.media3.common.MediaItem
import androidx.media3.common.Player
import androidx.media3.common.util.UnstableApi
import androidx.media3.exoplayer.ExoPlayer
import androidx.media3.exoplayer.SeekParameters
import androidx.media3.exoplayer.video.VideoFrameMetadataListener
import com.collector.videoeditor.engine.LiveWatermarkPreviewer
import com.collector.videoeditor.model.EditedTimelineMapper
import com.collector.videoeditor.model.EditorTab
import com.collector.videoeditor.ui.theme.EditorColors
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlin.math.abs

@androidx.annotation.OptIn(UnstableApi::class)
@Composable
fun EditorScreen(
    state: EditorUiState,
    viewModel: EditorViewModel,
    onBack: () -> Unit
) {
    val video = state.video ?: return
    val context = LocalContext.current

    val exoPlayer = remember(video.uri) {
        ExoPlayer.Builder(context).build().apply {
            setSeekParameters(SeekParameters.CLOSEST_SYNC)
            setMediaItem(MediaItem.fromUri(video.uri))
            prepare()
            playWhenReady = false
        }
    }

    // Coalescing live scrubber with auto-EXACT settle:
    // 1. Rapid coarse drag -> CLOSEST_SYNC (~15ms single I-frame decode -> fluid live preview!)
    // 2. The moment finger pauses (~110ms), is in zoomed mode, or releases -> uninterrupted SeekParameters.EXACT
    //    (waits cleanly for STATE_READY up to 600ms so the video frame ALWAYS matches the bottom timecode 100%!)
    val scrubberScope = rememberCoroutineScope()
    val scrubber = remember(exoPlayer) {
        object {
            var inFlight = false
            var pendingMs: Long? = null
            var pendingExact: Boolean = false
            var lastDispatchedMs: Long = -1L
            var lastDispatchedExact: Boolean = false
            var watchdogJob: kotlinx.coroutines.Job? = null
            var exactRefineJob: kotlinx.coroutines.Job? = null

            fun dispatchNow(ms: Long, exact: Boolean) {
                if (!exact && lastDispatchedMs >= 0 && abs(ms - lastDispatchedMs) < 50L) {
                    return
                }
                inFlight = true
                lastDispatchedMs = ms
                lastDispatchedExact = exact
                exoPlayer.setSeekParameters(if (exact) SeekParameters.EXACT else SeekParameters.CLOSEST_SYNC)
                exoPlayer.seekTo(ms)

                watchdogJob?.cancel()
                watchdogJob = scrubberScope.launch {
                    // Give EXACT seeks full time (600ms) to decode across 3-second 50fps GOPs without interruption!
                    delay(if (exact) 600L else 55L)
                    onSeekSettled()
                }
            }

            fun request(ms: Long, exact: Boolean) {
                if (exoPlayer.isPlaying) exoPlayer.pause()
                viewModel.setPlayheadMs(ms)
                exactRefineJob?.cancel()

                if (!inFlight) {
                    dispatchNow(ms, exact)
                } else {
                    pendingMs = ms
                    pendingExact = pendingExact || exact
                }

                // If this was a fast CLOSEST_SYNC seek, schedule an automatic EXACT frame refinement
                // 110ms after the finger slows/pauses so the displayed video ALWAYS matches the exact timecode!
                if (!exact) {
                    exactRefineJob = scrubberScope.launch {
                        delay(110L)
                        if (!inFlight && (!lastDispatchedExact || abs(lastDispatchedMs - ms) > 30L)) {
                            dispatchNow(ms, true)
                        } else if (inFlight) {
                            pendingMs = ms
                            pendingExact = true
                        }
                    }
                }
            }

            fun onSeekSettled() {
                watchdogJob?.cancel()
                inFlight = false
                val nextMs = pendingMs
                val nextExact = pendingExact
                if (nextMs != null) {
                    pendingMs = null
                    pendingExact = false
                    dispatchNow(nextMs, nextExact)
                }
            }
        }
    }

    DisposableEffect(exoPlayer) {
        val mainHandler = Handler(Looper.getMainLooper())
        val listener = object : Player.Listener {
            override fun onIsPlayingChanged(isPlaying: Boolean) {
                viewModel.setPlaying(isPlaying)
            }
            override fun onPlaybackStateChanged(playbackState: Int) {
                if (playbackState == Player.STATE_READY && scrubber.inFlight) {
                    scrubber.onSeekSettled()
                }
            }
            override fun onRenderedFirstFrame() {
                if (scrubber.inFlight) {
                    scrubber.onSeekSettled()
                }
            }
        }
        // Fires on EVERY rendered video frame (including EVERY paused exact seek!) -> eliminates 600ms watchdog lag!
        val frameListener = VideoFrameMetadataListener { _, _, _, _ ->
            if (scrubber.inFlight) {
                mainHandler.post {
                    if (scrubber.inFlight) scrubber.onSeekSettled()
                }
            }
        }
        exoPlayer.addListener(listener)
        exoPlayer.setVideoFrameMetadataListener(frameListener)
        onDispose {
            scrubber.watchdogJob?.cancel()
            scrubber.exactRefineJob?.cancel()
            exoPlayer.clearVideoFrameMetadataListener(frameListener)
            exoPlayer.removeListener(listener)
            exoPlayer.release()
        }
    }

    // Real-time live playback watermark removal previewer matched to video aspect ratio for sharp silhouette preview!
    val livePreviewer = remember(video.displayWidth, video.displayHeight) {
        val maxSide = 640f
        val scale = maxSide / maxOf(video.displayWidth, video.displayHeight).coerceAtLeast(1)
        val pw = ((video.displayWidth * scale).toInt() and 1.inv()).coerceIn(256, 640)
        val ph = ((video.displayHeight * scale).toInt() and 1.inv()).coerceIn(256, 640)
        LiveWatermarkPreviewer(pw, ph)
    }
    var textureViewRef by remember { mutableStateOf<TextureView?>(null) }
    var liveOverlayBitmap by remember { mutableStateOf<Bitmap?>(null) }
    var liveOverlayFrameTick by remember { mutableIntStateOf(0) }

    DisposableEffect(livePreviewer) {
        onDispose { livePreviewer.release() }
    }

    val curWatermarks by rememberUpdatedState(state.watermarks)
    val curLivePreviewEnabled by rememberUpdatedState(state.liveRemovalPreviewEnabled)
    val curIsDrawingManual by rememberUpdatedState(state.isDrawingWatermarkBox)

    LaunchedEffect(exoPlayer, state.hasActiveWatermarks, state.liveRemovalPreviewEnabled, state.isDrawingWatermarkBox) {
        if (!state.hasActiveWatermarks || !state.liveRemovalPreviewEnabled || state.isDrawingWatermarkBox) {
            liveOverlayBitmap = null
            return@LaunchedEffect
        }
        while (true) {
            val tv = textureViewRef
            val enabledTracks = curWatermarks.filter { it.enabled }
            if (tv != null && tv.isAvailable && enabledTracks.isNotEmpty() && curLivePreviewEnabled && !curIsDrawingManual) {
                val posMs = if (exoPlayer.isPlaying) exoPlayer.currentPosition else state.playheadMs
                val bmp = livePreviewer.renderLiveOverlay(tv, enabledTracks, posMs)
                liveOverlayBitmap = bmp
                liveOverlayFrameTick++
            } else {
                if (liveOverlayBitmap != null) liveOverlayBitmap = null
            }
            delay(if (exoPlayer.isPlaying) 36L else 120L)
        }
    }

    // Track whether user is actively dragging a crop handle
    var isCropHandleDragging by remember { mutableStateOf(false) }

    // Two-finger pinch-zoom & pan state for Watermark manual selection (up to 6x zoom for tiny text!)
    var wmZoomScale by remember { mutableFloatStateOf(1f) }
    var wmPanX by remember { mutableFloatStateOf(0f) }
    var wmPanY by remember { mutableFloatStateOf(0f) }

    // Auto-reset watermark zoom when exiting manual selection or changing tabs
    LaunchedEffect(state.activeTab, state.isDrawingWatermarkBox) {
        if (state.activeTab != EditorTab.WATERMARK || !state.isDrawingWatermarkBox) {
            wmZoomScale = 1f
            wmPanX = 0f
            wmPanY = 0f
        }
    }

    // Release ExoPlayer's hardware video decoder cleanly while exporting so Exynos/Snapdragon MFC
    // gives 100% exclusive resources to VideoExporter (prevents 1% stall on export!), then restore seamlessly.
    var wasStoppedForExport by remember { mutableStateOf(false) }
    LaunchedEffect(state.isExporting) {
        if (state.isExporting) {
            exoPlayer.stop()
            wasStoppedForExport = true
        } else if (wasStoppedForExport) {
            wasStoppedForExport = false
            exoPlayer.prepare()
            exoPlayer.setSeekParameters(SeekParameters.EXACT)
            exoPlayer.seekTo(viewModel.uiState.value.playheadMs)
        }
    }

    // Whenever switching away from Timeline tab or modifying segments, snap ExoPlayer into a kept segment immediately!
    LaunchedEffect(state.activeTab, state.effectiveSegments) {
        if (state.activeTab != EditorTab.TIMELINE && state.effectiveSegments.isNotEmpty()) {
            val curPos = exoPlayer.currentPosition
            if (!EditedTimelineMapper.isInKeptSegment(state.effectiveSegments, curPos)) {
                val snapped = EditedTimelineMapper.nearestKeptSourceMs(state.effectiveSegments, curPos)
                exoPlayer.setSeekParameters(SeekParameters.EXACT)
                exoPlayer.seekTo(snapped)
                viewModel.setPlayheadMs(snapped)
            }
        }
    }

    // Real-time playhead polling + tight lookahead skip over discarded/trimmed-out regions (exact Galaxy Gallery behavior!)
    val currentSegments by rememberUpdatedState(state.effectiveSegments)
    LaunchedEffect(exoPlayer) {
        while (true) {
            if (exoPlayer.isPlaying) {
                val pos = exoPlayer.currentPosition
                val segs = currentSegments
                val activeKept = segs.firstOrNull { it.keep && pos >= it.startMs && pos < (it.endMs - 35L).coerceAtLeast(it.startMs + 1L) }
                if (activeKept != null) {
                    viewModel.setPlayheadMs(pos)
                } else {
                    val nextKept = segs.firstOrNull { it.keep && it.startMs > pos - 35L && (it.endMs - 35L) > pos }
                    if (nextKept != null && nextKept.startMs > pos) {
                        exoPlayer.setSeekParameters(SeekParameters.EXACT)
                        exoPlayer.seekTo(nextKept.startMs)
                        viewModel.setPlayheadMs(nextKept.startMs)
                    } else {
                        val firstKept = segs.firstOrNull { it.keep }
                        exoPlayer.pause()
                        if (firstKept != null) {
                            exoPlayer.setSeekParameters(SeekParameters.EXACT)
                            exoPlayer.seekTo(firstKept.startMs)
                            viewModel.setPlayheadMs(firstKept.startMs)
                        }
                    }
                }
            }
            delay(30L)
        }
    }

    // Brief Galaxy Gallery-style Play/Pause pulse indicator when tapping video preview
    var tapPulseVisible by remember { mutableStateOf(false) }
    var tapPulsePlaying by remember { mutableStateOf(false) }
    var tapPulseJob by remember { mutableStateOf<kotlinx.coroutines.Job?>(null) }

    fun togglePlayPause(showTapPulse: Boolean = false) {
        val segs = viewModel.uiState.value.effectiveSegments
        if (exoPlayer.isPlaying) {
            exoPlayer.pause()
            if (showTapPulse) {
                tapPulsePlaying = false
                tapPulseVisible = true
                tapPulseJob?.cancel()
                tapPulseJob = scrubberScope.launch { delay(550L); tapPulseVisible = false }
            }
        } else {
            val pos = exoPlayer.currentPosition
            val inKept = segs.any { it.keep && pos >= it.startMs && pos < (it.endMs - 50L) }
            if (!inKept) {
                val target = segs.firstOrNull { it.keep && it.startMs >= pos }
                    ?: segs.firstOrNull { it.keep }
                if (target != null) {
                    exoPlayer.setSeekParameters(SeekParameters.EXACT)
                    exoPlayer.seekTo(target.startMs)
                    viewModel.setPlayheadMs(target.startMs)
                }
            }
            exoPlayer.play()
            if (showTapPulse) {
                tapPulsePlaying = true
                tapPulseVisible = true
                tapPulseJob?.cancel()
                tapPulseJob = scrubberScope.launch { delay(550L); tapPulseVisible = false }
            }
        }
    }

    val seekTo: (Long, Boolean) -> Unit = remember(scrubber) {
        { ms, exact -> scrubber.request(ms, exact) }
    }

    // Sync external ViewModel-driven playhead jumps (e.g., trim snap into kept segment)
    LaunchedEffect(state.playheadMs) {
        if (!exoPlayer.isPlaying && !scrubber.inFlight && abs(scrubber.lastDispatchedMs - state.playheadMs) > 400L) {
            scrubber.request(state.playheadMs, true)
        }
    }

    val videoAspect = (video.displayWidth.toFloat() / video.displayHeight.toFloat().coerceAtLeast(1f)).coerceIn(0.3f, 3.5f)

    // Zoom-to-crop-preview logic:
    // - On CROP tab: zoom into cropped region (hiding unselected outer areas) when NOT actively dragging a corner/edge handle!
    // - On TIMELINE tab: show cropped region cleanly when user has cropped!
    // - On WATERMARK tab: always show full frame so watermark coordinates map 1:1 cleanly!
    val shouldZoomCrop = !state.cropRect.isFullFrame() && (
        (state.activeTab == EditorTab.CROP && !isCropHandleDragging) ||
            state.activeTab == EditorTab.TIMELINE
        )

    val zoomAnim by animateFloatAsState(
        targetValue = if (shouldZoomCrop) 1f else 0f,
        animationSpec = spring(dampingRatio = 0.85f, stiffness = Spring.StiffnessMediumLow),
        label = "cropZoomAnim"
    )

    val cropAspect = (videoAspect * (state.cropRect.width / state.cropRect.height.coerceAtLeast(0.05f))).coerceIn(0.3f, 3.5f)
    val targetViewportAspect = videoAspect + (cropAspect - videoAspect) * zoomAnim

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(EditorColors.Black)
            .statusBarsPadding()
            .navigationBarsPadding()
    ) {
        // ==================== TOP BAR ====================
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .height(52.dp)
                .padding(horizontal = 8.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            IconButton(onClick = onBack) {
                Icon(Icons.AutoMirrored.Rounded.ArrowBack, contentDescription = "뒤로", tint = EditorColors.TextPrimary)
            }
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    text = video.displayName,
                    color = EditorColors.TextPrimary,
                    fontSize = 14.sp,
                    fontWeight = FontWeight.SemiBold,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
                Text(
                    text = "${video.displayWidth}×${video.displayHeight} · ${video.fps.toInt()}fps · ${formatFileSize(video.fileSizeBytes)}",
                    color = EditorColors.TextSecondary,
                    fontSize = 11.sp
                )
            }

            IconButton(onClick = { viewModel.undo() }, enabled = state.canUndo) {
                Icon(
                    Icons.AutoMirrored.Rounded.Undo,
                    contentDescription = "실행 취소",
                    tint = if (state.canUndo) EditorColors.TextPrimary else EditorColors.TextMuted
                )
            }
            IconButton(onClick = { viewModel.redo() }, enabled = state.canRedo) {
                Icon(
                    Icons.AutoMirrored.Rounded.Redo,
                    contentDescription = "다시 실행",
                    tint = if (state.canRedo) EditorColors.TextPrimary else EditorColors.TextMuted
                )
            }
            Spacer(Modifier.width(4.dp))
            Button(
                onClick = {
                    exoPlayer.pause()
                    viewModel.openSaveSheet()
                },
                shape = RoundedCornerShape(20.dp),
                colors = ButtonDefaults.buttonColors(containerColor = EditorColors.OneUiBlue),
                contentPadding = PaddingValues(horizontal = 16.dp, vertical = 6.dp),
                modifier = Modifier.height(36.dp)
            ) {
                Text("저장", color = Color.White, fontSize = 13.sp, fontWeight = FontWeight.Bold)
            }
        }

        // ==================== VIDEO PREVIEW CANVAS (100% Unobstructed — No Play Button On Video!) ====================
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .weight(1f)
                .background(EditorColors.Black)
                .padding(horizontal = 10.dp, vertical = 6.dp),
            contentAlignment = Alignment.Center
        ) {
            var vpW by remember { mutableFloatStateOf(1f) }
            var vpH by remember { mutableFloatStateOf(1f) }

            // Viewport container smoothly animates aspect ratio & clips unselected outer areas when cropped!
            val canTapToTogglePlay = state.activeTab == EditorTab.TIMELINE ||
                (state.activeTab == EditorTab.WATERMARK && !state.isDrawingWatermarkBox)
            Box(
                modifier = Modifier
                    .aspectRatio(targetViewportAspect)
                    .fillMaxSize()
                    .clip(RoundedCornerShape(10.dp))
                    .clipToBounds()
                    .onSizeChanged {
                        vpW = it.width.toFloat().coerceAtLeast(1f)
                        vpH = it.height.toFloat().coerceAtLeast(1f)
                    }
                    .then(
                        if (canTapToTogglePlay) {
                            Modifier.clickable(
                                interactionSource = remember { MutableInteractionSource() },
                                indication = null
                            ) { togglePlayPause(showTapPulse = true) }
                        } else Modifier
                    )
            ) {
                // Exact mathematical zoom & pan transform so cropped region fills 100% of viewport when zoomAnim == 1f!
                val c = state.cropRect
                val cx = (c.left + c.right) / 2f
                val cy = (c.top + c.bottom) / 2f
                val targetScaleX = 1f / c.width.coerceAtLeast(0.05f)
                val targetScaleY = 1f / c.height.coerceAtLeast(0.05f)

                val useWmZoom = state.activeTab == EditorTab.WATERMARK && state.isDrawingWatermarkBox && wmZoomScale > 1.001f
                val curScaleX = if (useWmZoom) wmZoomScale else 1f + (targetScaleX - 1f) * zoomAnim
                val curScaleY = if (useWmZoom) wmZoomScale else 1f + (targetScaleY - 1f) * zoomAnim
                val curTx = if (useWmZoom) wmPanX else ((0.5f - cx) * vpW * targetScaleX) * zoomAnim
                val curTy = if (useWmZoom) wmPanY else ((0.5f - cy) * vpH * targetScaleY) * zoomAnim

                // Live TextureView + Real-time Watermark Masking Overlay inside the SAME crop transform!
                Box(
                    modifier = Modifier
                        .fillMaxSize()
                        .graphicsLayer {
                            transformOrigin = TransformOrigin.Center
                            scaleX = curScaleX
                            scaleY = curScaleY
                            translationX = curTx
                            translationY = curTy
                        }
                ) {
                    AndroidView(
                        factory = { ctx ->
                            TextureView(ctx).apply {
                                layoutParams = ViewGroup.LayoutParams(
                                    ViewGroup.LayoutParams.MATCH_PARENT,
                                    ViewGroup.LayoutParams.MATCH_PARENT
                                )
                                exoPlayer.setVideoTextureView(this)
                                textureViewRef = this
                            }
                        },
                        update = { tv ->
                            exoPlayer.setVideoTextureView(tv)
                            if (textureViewRef !== tv) textureViewRef = tv
                        },
                        modifier = Modifier.fillMaxSize()
                    )

                    val liveBmp = liveOverlayBitmap
                    if (liveBmp != null && state.liveRemovalPreviewEnabled && !state.isDrawingWatermarkBox) {
                        key(liveOverlayFrameTick) {
                            Image(
                                bitmap = liveBmp.asImageBitmap(),
                                contentDescription = null,
                                contentScale = ContentScale.FillBounds,
                                modifier = Modifier.fillMaxSize()
                            )
                        }
                    }
                }

                // Interactive Crop Overlay (Pinch Zoom + Corner/Edge Handles + Auto-Zoom on Release)
                if (state.activeTab == EditorTab.CROP) {
                    CropOverlayBox(
                        cropRect = state.cropRect,
                        aspectPreset = state.aspectPreset,
                        videoAspect = videoAspect,
                        isZoomedPreview = shouldZoomCrop,
                        modifier = Modifier.fillMaxSize(),
                        onInteractingChanged = { interacting -> isCropHandleDragging = interacting },
                        onCropChange = { rect, recordUndo -> viewModel.updateCropRect(rect, recordUndo) }
                    )
                }

                // Interactive Fixed-Region Watermark Box Overlay (with 1x..6x Pinch Zoom & Pan!)
                if (state.activeTab == EditorTab.WATERMARK) {
                    WatermarkOverlayCanvas(
                        tracks = if (state.showTrackingBoxes) state.watermarks else emptyList(),
                        selectedTrackId = state.selectedWatermarkId,
                        playheadMs = state.playheadMs,
                        isDrawing = state.isDrawingWatermarkBox,
                        manualBoxRect = state.manualBoxRect,
                        zoomScale = wmZoomScale,
                        panX = wmPanX,
                        panY = wmPanY,
                        modifier = Modifier.fillMaxSize(),
                        onZoomPanChange = { s, tx, ty ->
                            wmZoomScale = s
                            wmPanX = tx
                            wmPanY = ty
                        },
                        onManualBoxChange = viewModel::updateManualBoxRect
                    )
                }

                // Brief Galaxy Gallery-style Play/Pause tap pulse (100% invisible when idle)
                androidx.compose.animation.AnimatedVisibility(
                    visible = tapPulseVisible,
                    enter = fadeIn(),
                    exit = fadeOut(),
                    modifier = Modifier.align(Alignment.Center)
                ) {
                    Box(
                        modifier = Modifier
                            .size(56.dp)
                            .clip(CircleShape)
                            .background(Color(0x99000000)),
                        contentAlignment = Alignment.Center
                    ) {
                        Icon(
                            imageVector = if (tapPulsePlaying) Icons.Rounded.PlayArrow else Icons.Rounded.Pause,
                            contentDescription = null,
                            tint = Color.White,
                            modifier = Modifier.size(32.dp)
                        )
                    }
                }
            }
        }

        // ==================== DEDICATED PLAYBACK CONTROL BAR + LIVE SCRUB BAR (ON CROP & WATERMARK TABS!) ====================
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .background(EditorColors.Black)
                .padding(horizontal = 16.dp, vertical = 4.dp)
        ) {
            // On Crop & Watermark tabs, scrub bar & timecode work strictly in EDITED (kept-only) timeline space!
            // Discarded segments from Timeline editing are completely skipped!
            if (state.activeTab != EditorTab.TIMELINE) {
                val editedDurMs = state.totalKeptDurationMs.coerceAtLeast(1L)
                val curEditedMs = EditedTimelineMapper.sourceToEditedMs(state.effectiveSegments, state.playheadMs)
                    .coerceIn(0L, editedDurMs)
                var latestScrubSourceMs by remember { mutableLongStateOf(state.playheadMs) }
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    Text(
                        text = "-1초",
                        color = EditorColors.TextSecondary,
                        fontSize = 11.sp,
                        fontWeight = FontWeight.SemiBold,
                        modifier = Modifier
                            .clip(RoundedCornerShape(8.dp))
                            .background(EditorColors.CardElevated)
                            .clickable {
                                val st = viewModel.uiState.value
                                val segs = st.effectiveSegments
                                val curEd = EditedTimelineMapper.sourceToEditedMs(segs, st.playheadMs)
                                val targetSrc = EditedTimelineMapper.editedToSourceMs(segs, (curEd - 1000L).coerceAtLeast(0L))
                                latestScrubSourceMs = targetSrc
                                seekTo(targetSrc, true)
                            }
                            .padding(horizontal = 7.dp, vertical = 4.dp)
                    )
                    Slider(
                        value = curEditedMs.toFloat(),
                        onValueChange = {
                            val st = viewModel.uiState.value
                            val edMs = it.toLong().coerceIn(0L, editedDurMs)
                            val srcMs = EditedTimelineMapper.editedToSourceMs(st.effectiveSegments, edMs)
                            latestScrubSourceMs = srcMs
                            seekTo(srcMs, false)
                        },
                        onValueChangeFinished = { seekTo(latestScrubSourceMs, true) },
                        valueRange = 0f..editedDurMs.toFloat(),
                        colors = SliderDefaults.colors(
                            thumbColor = if (state.isDrawingWatermarkBox) EditorColors.TrimYellow else Color.White,
                            activeTrackColor = if (state.isDrawingWatermarkBox) EditorColors.TrimYellow else EditorColors.OneUiBlue,
                            inactiveTrackColor = EditorColors.CardElevated
                        ),
                        modifier = Modifier.weight(1f).height(28.dp)
                    )
                    Text(
                        text = "+1초",
                        color = EditorColors.TextSecondary,
                        fontSize = 11.sp,
                        fontWeight = FontWeight.SemiBold,
                        modifier = Modifier
                            .clip(RoundedCornerShape(8.dp))
                            .background(EditorColors.CardElevated)
                            .clickable {
                                val st = viewModel.uiState.value
                                val segs = st.effectiveSegments
                                val curEd = EditedTimelineMapper.sourceToEditedMs(segs, st.playheadMs)
                                val targetSrc = EditedTimelineMapper.editedToSourceMs(segs, (curEd + 1000L).coerceAtMost(editedDurMs))
                                latestScrubSourceMs = targetSrc
                                seekTo(targetSrc, true)
                            }
                            .padding(horizontal = 7.dp, vertical = 4.dp)
                    )
                }
            }

            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(vertical = 3.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Box(
                        modifier = Modifier
                            .size(36.dp)
                            .clip(CircleShape)
                            .background(EditorColors.CardElevated)
                            .clickable { togglePlayPause(showTapPulse = false) },
                        contentAlignment = Alignment.Center
                    ) {
                        Icon(
                            imageVector = if (state.isPlaying) Icons.Rounded.Pause else Icons.Rounded.PlayArrow,
                            contentDescription = "재생/일시정지",
                            tint = Color.White,
                            modifier = Modifier.size(21.dp)
                        )
                    }
                    Spacer(Modifier.width(10.dp))
                    val displayCurMs = if (state.activeTab == EditorTab.TIMELINE) {
                        state.playheadMs
                    } else {
                        EditedTimelineMapper.sourceToEditedMs(state.effectiveSegments, state.playheadMs)
                    }
                    val displayTotMs = if (state.activeTab == EditorTab.TIMELINE) {
                        video.durationMs
                    } else {
                        state.totalKeptDurationMs
                    }
                    Text(
                        text = formatPreciseTimeMs(displayCurMs),
                        color = EditorColors.TextPrimary,
                        fontSize = 13.sp,
                        fontWeight = FontWeight.Bold
                    )
                    Text(
                        text = " / ${formatTimeMs(displayTotMs)}",
                        color = EditorColors.TextSecondary,
                        fontSize = 12.sp
                    )
                }

                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    if (!state.cropRect.isFullFrame()) {
                        Box(
                            modifier = Modifier
                                .clip(RoundedCornerShape(10.dp))
                                .background(EditorColors.OneUiBlueSoft)
                                .padding(horizontal = 7.dp, vertical = 3.dp)
                        ) {
                            Text("크롭 적용", color = EditorColors.OneUiBlue, fontSize = 10.sp, fontWeight = FontWeight.SemiBold)
                        }
                    }
                    val discCount = state.effectiveSegments.count { !it.keep }
                    Text(
                        text = "결과 ${formatTimeMs(state.totalKeptDurationMs)}" + if (discCount > 0 && !state.isDirectTrimMode) " (${discCount}곳 제거)" else "",
                        color = EditorColors.KeepGreen,
                        fontSize = 12.sp,
                        fontWeight = FontWeight.SemiBold
                    )
                }
            }
        }

        // ==================== ACTIVE TOOL PANEL ====================
        when (state.activeTab) {
            EditorTab.TIMELINE -> TimelinePanel(
                state = state,
                onSeek = seekTo,
                onTrimHandleDragStart = viewModel::recordTrimHandleUndo,
                onUpdateSelection = viewModel::updateSelectionRange,
                onKeepSelectedOnly = viewModel::keepSelectedDiscardOutside,
                onCutAndSplice = viewModel::cutSelectedAndSpliceRemaining,
                onAddKeepSelection = viewModel::addSelectedAsKeepRegion,
                onSplitAtPlayhead = viewModel::splitAtPlayhead,
                onToggleSegment = viewModel::toggleSegmentKeep,
                onResetTimeline = viewModel::resetTimeline
            )

            EditorTab.CROP -> CropPanel(
                video = video,
                cropRect = state.cropRect,
                selectedPreset = state.aspectPreset,
                onSelectPreset = { preset ->
                    isCropHandleDragging = false
                    viewModel.applyAspectRatio(preset)
                },
                onResetCrop = {
                    isCropHandleDragging = false
                    viewModel.resetCrop()
                }
            )

            EditorTab.WATERMARK -> WatermarkPanel(
                state = state,
                onStartAddBox = {
                    exoPlayer.pause()
                    viewModel.startAddWatermarkBox()
                },
                onStartEditBox = {
                    exoPlayer.pause()
                    viewModel.startEditSelectedWatermarkBox()
                },
                onCancelBox = viewModel::cancelWatermarkBox,
                onConfirmBox = viewModel::confirmManualWatermarkBox,
                onToggleLivePreview = viewModel::toggleLiveRemovalPreview,
                onToggleBoxes = viewModel::toggleShowTrackingBoxes,
                onSelectTrack = viewModel::selectWatermark,
                onUpdateMode = viewModel::updateWatermarkMode,
                onUpdateMosaicSize = viewModel::updateWatermarkMosaicSize,
                onToggleSilhouetteMode = viewModel::toggleWatermarkSilhouetteMode,
                onApplyIntervalPreset = viewModel::applyWatermarkIntervalPreset,
                onToggleEnabled = viewModel::toggleWatermarkEnabled,
                onDeleteTrack = viewModel::deleteWatermark
            )
        }

        // ==================== BOTTOM MODE NAVIGATION BAR ====================
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .background(EditorColors.Black)
                .padding(horizontal = 16.dp, vertical = 10.dp),
            horizontalArrangement = Arrangement.SpaceEvenly,
            verticalAlignment = Alignment.CenterVertically
        ) {
            EditorModeTabItem(
                icon = Icons.Rounded.ContentCut,
                label = EditorTab.TIMELINE.labelKo,
                selected = state.activeTab == EditorTab.TIMELINE,
                badgeCount = state.effectiveSegments.count { !it.keep },
                onClick = { viewModel.setActiveTab(EditorTab.TIMELINE) }
            )
            EditorModeTabItem(
                icon = Icons.Rounded.Crop,
                label = EditorTab.CROP.labelKo,
                selected = state.activeTab == EditorTab.CROP,
                badgeCount = if (state.cropRect.isFullFrame()) 0 else 1,
                onClick = { viewModel.setActiveTab(EditorTab.CROP) }
            )
            EditorModeTabItem(
                icon = Icons.Rounded.AutoFixHigh,
                label = EditorTab.WATERMARK.labelKo,
                selected = state.activeTab == EditorTab.WATERMARK,
                badgeCount = state.watermarks.count { it.enabled },
                onClick = { viewModel.setActiveTab(EditorTab.WATERMARK) }
            )
        }
    }

    if (state.showSaveSheet) {
        SaveDialog(
            state = state,
            onUpdateConfig = viewModel::updateExportConfig,
            onStartExport = {
                exoPlayer.stop()
                wasStoppedForExport = true
                viewModel.startExport()
            },
            onCancelExport = viewModel::cancelExport,
            onDismiss = viewModel::dismissSaveSheet
        )
    }

    if (state.errorMessage != null) {
        AlertDialog(
            onDismissRequest = viewModel::clearError,
            confirmButton = {
                TextButton(onClick = viewModel::clearError) { Text("확인", color = EditorColors.OneUiBlue) }
            },
            title = { Text("알림", color = EditorColors.TextPrimary) },
            text = { Text(state.errorMessage, color = EditorColors.TextSecondary) },
            containerColor = EditorColors.CardDark
        )
    }
}

@Composable
private fun EditorModeTabItem(
    icon: androidx.compose.ui.graphics.vector.ImageVector,
    label: String,
    selected: Boolean,
    badgeCount: Int,
    onClick: () -> Unit
) {
    val tint = if (selected) EditorColors.OneUiBlue else EditorColors.TextSecondary
    Column(
        modifier = Modifier
            .clip(RoundedCornerShape(16.dp))
            .clickable(onClick = onClick)
            .padding(horizontal = 16.dp, vertical = 6.dp),
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        Box {
            Icon(icon, contentDescription = label, tint = tint, modifier = Modifier.size(22.dp))
            if (badgeCount > 0) {
                Box(
                    modifier = Modifier
                        .align(Alignment.TopEnd)
                        .offset(x = 6.dp, y = (-4).dp)
                        .size(14.dp)
                        .clip(CircleShape)
                        .background(EditorColors.KeepGreen),
                    contentAlignment = Alignment.Center
                ) {
                    Text(badgeCount.toString(), color = Color.Black, fontSize = 9.sp, fontWeight = FontWeight.Bold)
                }
            }
        }
        Spacer(Modifier.height(3.dp))
        Text(
            text = label,
            color = tint,
            fontSize = 11.sp,
            fontWeight = if (selected) FontWeight.Bold else FontWeight.Normal
        )
    }
}
