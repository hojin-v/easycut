package com.collector.videoeditor.ui

import android.graphics.Bitmap
import androidx.compose.animation.core.animateDpAsState
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.calculateCentroid
import androidx.compose.foundation.gestures.calculatePan
import androidx.compose.foundation.gestures.calculateZoom
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.CallSplit
import androidx.compose.material.icons.rounded.AddCircleOutline
import androidx.compose.material.icons.rounded.ContentCut
import androidx.compose.material.icons.rounded.DeleteSweep
import androidx.compose.material.icons.rounded.RestartAlt
import androidx.compose.material.icons.rounded.ZoomOutMap
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.TransformOrigin
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.input.pointer.positionChanged
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.collector.videoeditor.engine.ThumbnailStripLoader
import com.collector.videoeditor.model.TimelineSegment
import com.collector.videoeditor.ui.theme.EditorColors
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlin.math.abs
import kotlin.math.roundToInt

/**
 * Samsung Galaxy Gallery-faithful Timeline Trim & Multi-Segment Splice Bar:
 * - Zero cluttered helper text or mode banners!
 * - Clean floating timestamp directly above the dragged handle (moves with finger, exact like Galaxy Gallery).
 * - Normal mode: centered filmstrip with clean side margins; fast live keyframe scrubbing.
 * - Hold-to-Zoom precision mode (hold handle ~0.5s):
 *   1) Filmstrip smoothly expands edge-to-edge AND keeps the handle anchored right under your finger (0 jump!).
 *   2) Loads real zoomed local thumbnails for the fine 8-second window!
 *   3) Enables sub-second (0.01s / frame-level) exact scrubbing + edge auto-panning!
 *   4) On release: smoothly contracts back to full timeline & renders exact cut frame!
 */
@Composable
fun TimelinePanel(
    state: EditorUiState,
    onSeek: (Long, Boolean) -> Unit,
    onTrimHandleDragStart: () -> Unit,
    onUpdateSelection: (Long, Long) -> Unit,
    onKeepSelectedOnly: () -> Unit,
    onCutAndSplice: () -> Unit,
    onAddKeepSelection: () -> Unit,
    onSplitAtPlayhead: () -> Unit,
    onToggleSegment: (Long) -> Unit,
    onResetTimeline: () -> Unit
) {
    val video = state.video ?: return
    val durationMs = video.durationMs.coerceAtLeast(1L)
    val context = LocalContext.current
    val haptic = LocalHapticFeedback.current
    val density = LocalDensity.current
    val scope = rememberCoroutineScope()

    // Galaxy Gallery hold-to-zoom & pinch-to-zoom state
    var isZoomed by remember { mutableStateOf(false) }
    var isPinchZoomed by remember { mutableStateOf(false) }
    var viewStartMs by remember(durationMs) { mutableLongStateOf(0L) }
    var viewEndMs by remember(durationMs) { mutableLongStateOf(durationMs) }
    var zoomedThumbs by remember { mutableStateOf<List<Bitmap>>(emptyList()) }
    var zoomedLoadedStartMs by remember { mutableLongStateOf(0L) }
    var zoomedLoadedEndMs by remember { mutableLongStateOf(0L) }

    // Floating single timecode pill right above the active handle (exact Galaxy Gallery style)
    var isDragging by remember { mutableStateOf(false) }
    var activeDragTarget by remember { mutableIntStateOf(-1) } // 1=Left, 2=Right, 0=Playhead, -1=None
    var activeHandleX by remember { mutableFloatStateOf(0f) }
    var activeTimeMs by remember { mutableLongStateOf(0L) }

    // Smoothly expand filmstrip horizontal padding from 22dp (normal) -> 0dp (edge-to-edge zoomed!) like Galaxy Gallery
    val sideMarginDp by animateDpAsState(
        targetValue = if (isZoomed) 0.dp else 22.dp,
        animationSpec = tween(durationMillis = 160),
        label = "filmstripExpand"
    )
    val sideMarginPx = with(density) { sideMarginDp.toPx() }

    LaunchedEffect(durationMs, isZoomed) {
        if (!isZoomed) {
            isPinchZoomed = false
            viewStartMs = 0L
            viewEndMs = durationMs
            zoomedThumbs = emptyList()
            zoomedLoadedStartMs = 0L
            zoomedLoadedEndMs = 0L
        }
    }

    // Load crisp unstretched local thumbnails in ~200ms (Stage 1) + exact-PTS refine (Stage 2)!
    LaunchedEffect(isZoomed, viewStartMs, viewEndMs) {
        if (isZoomed) {
            if (zoomedThumbs.isNotEmpty()) {
                delay(120L)
            }
            val reqS = viewStartMs
            val reqE = viewEndMs
            val loaded = ThumbnailStripLoader.loadRangeThumbnails(
                context = context,
                video = video,
                startMs = reqS,
                endMs = reqE,
                count = 8,
                thumbW = 120,
                thumbH = 72,
                exactFrames = true,
                onFastReady = { fastTiles ->
                    if (isZoomed && fastTiles.isNotEmpty()) {
                        zoomedThumbs = fastTiles
                        zoomedLoadedStartMs = reqS
                        zoomedLoadedEndMs = reqE
                    }
                }
            )
            if (isZoomed && loaded.isNotEmpty()) {
                zoomedThumbs = loaded
                zoomedLoadedStartMs = reqS
                zoomedLoadedEndMs = reqE
            }
        }
    }

    val viewSpanMs = (viewEndMs - viewStartMs).coerceAtLeast(500L)

    Column(
        modifier = Modifier
            .fillMaxWidth()
            .background(EditorColors.SurfaceDark)
            .padding(top = 4.dp, bottom = 10.dp)
    ) {
        // Floating One UI Timecode Pill directly above the active handle + zoom-reset pill when pinch-zoomed
        var containerWidthPx by remember { mutableFloatStateOf(1f) }
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .height(26.dp)
                .onSizeChanged { containerWidthPx = it.width.toFloat().coerceAtLeast(1f) }
        ) {
            if (isDragging) {
                val labelText = if (isZoomed) formatPreciseTimeMs(activeTimeMs) else formatTimeMs(activeTimeMs)
                val pillHalfW = with(density) { (if (isZoomed) 40.dp else 28.dp).toPx() }
                val clampedX = (activeHandleX - pillHalfW).coerceIn(8f, (containerWidthPx - pillHalfW * 2f - 8f).coerceAtLeast(8f))
                Box(
                    modifier = Modifier
                        .offset { IntOffset(clampedX.roundToInt(), 0) }
                        .clip(RoundedCornerShape(10.dp))
                        .background(EditorColors.CardElevated)
                        .padding(horizontal = 8.dp, vertical = 2.dp)
                ) {
                    Text(
                        text = labelText,
                        color = if (activeDragTarget == 1 || activeDragTarget == 2) EditorColors.TrimYellow else Color.White,
                        fontSize = 12.sp,
                        fontWeight = FontWeight.Bold
                    )
                }
            } else if (isPinchZoomed) {
                val zoomRatio = (durationMs.toFloat() / viewSpanMs.toFloat()).coerceAtLeast(1f)
                Row(
                    modifier = Modifier
                        .align(Alignment.CenterEnd)
                        .padding(end = 12.dp)
                        .clip(RoundedCornerShape(10.dp))
                        .background(EditorColors.CardElevated)
                        .clickable {
                            isPinchZoomed = false
                            isZoomed = false
                        }
                        .padding(horizontal = 8.dp, vertical = 2.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Icon(Icons.Rounded.ZoomOutMap, contentDescription = null, tint = EditorColors.OneUiBlue, modifier = Modifier.size(13.dp))
                    Spacer(Modifier.width(4.dp))
                    Text(
                        text = "${"%.1f".format(zoomRatio)}x · 전체 보기",
                        color = EditorColors.OneUiBlue,
                        fontSize = 11.sp,
                        fontWeight = FontWeight.SemiBold
                    )
                }
            }
        }

        // Interactive Galaxy Gallery Filmstrip Trim Bar (Hold-to-Zoom + Two-Finger Pinch-to-Zoom!)
        var stripWidthPx by remember { mutableFloatStateOf(1f) }
        val curSelStart by rememberUpdatedState(state.selectionStartMs)
        val curSelEnd by rememberUpdatedState(state.selectionEndMs)
        val curPlayhead by rememberUpdatedState(state.playheadMs)
        val curViewStart by rememberUpdatedState(viewStartMs)
        val curViewEnd by rememberUpdatedState(viewEndMs)
        val curZoomed by rememberUpdatedState(isZoomed)
        val curPinchZoomed by rememberUpdatedState(isPinchZoomed)
        val curMarginPx by rememberUpdatedState(sideMarginPx)

        val handleVisualW = with(density) { 15.dp.toPx() }

        Box(
            modifier = Modifier
                .fillMaxWidth()
                .height(66.dp)
                .onSizeChanged { stripWidthPx = it.width.toFloat().coerceAtLeast(1f) }
                .pointerInput(durationMs) {
                    awaitEachGesture {
                        val down = awaitFirstDown(requireUnconsumed = false)
                        val padNormal = with(density) { 22.dp.toPx() }

                        fun activePad(): Float = if (curZoomed) 0f else padNormal

                        fun msToX(ms: Long): Float {
                            val pad = activePad()
                            val usableW = (stripWidthPx - pad * 2f).coerceAtLeast(1f)
                            val span = (curViewEnd - curViewStart).coerceAtLeast(1L)
                            return pad + ((ms - curViewStart).toFloat() / span.toFloat()) * usableW
                        }

                        fun xToMs(x: Float): Long {
                            val pad = activePad()
                            val usableW = (stripWidthPx - pad * 2f).coerceAtLeast(1f)
                            val span = (curViewEnd - curViewStart).coerceAtLeast(1L)
                            val frac = ((x - pad) / usableW).coerceIn(0f, 1f)
                            return (curViewStart + (frac * span).toLong()).coerceIn(0L, durationMs)
                        }

                        // Center hit-test on the actual visual handle bars (left sits left of leftX, right sits right of rightX)
                        val leftVisualCenterX = msToX(curSelStart) - handleVisualW * 0.5f
                        val rightVisualCenterX = msToX(curSelEnd) + handleVisualW * 0.5f
                        val dL = abs(down.position.x - leftVisualCenterX)
                        val dR = abs(down.position.x - rightVisualCenterX)
                        val hitRadius = with(density) { 32.dp.toPx() }

                        // 1 = Left handle, 2 = Right handle, 0 = Playhead scrub
                        val dragTarget = when {
                            dL <= hitRadius && dL <= dR && curSelStart in curViewStart..curViewEnd -> 1
                            dR <= hitRadius && curSelEnd in curViewStart..curViewEnd -> 2
                            else -> 0
                        }

                        var undoRecordedForDrag = false
                        var wasPinching = false
                        var enteredHoldZoom = false

                        var lastTargetMs = when (dragTarget) {
                            1 -> curSelStart
                            2 -> curSelEnd
                            else -> xToMs(down.position.x)
                        }
                        if (dragTarget == 1 || dragTarget == 2) {
                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                        }
                        isDragging = true
                        activeDragTarget = dragTarget
                        activeHandleX = msToX(lastTargetMs)
                        activeTimeMs = lastTargetMs
                        onSeek(lastTargetMs, false)

                        var holdAnchorX = down.position.x
                        var holdJob: Job? = null
                        var edgePanJob: Job? = null
                        var latestFingerX = down.position.x

                        fun scheduleHoldZoom() {
                            holdJob?.cancel()
                            if (curZoomed || durationMs <= 12_000L) return
                            holdJob = scope.launch {
                                // Galaxy Gallery crisp 500ms hold-to-zoom!
                                delay(500L)
                                val anchorMs = when (dragTarget) {
                                    1 -> curSelStart
                                    2 -> curSelEnd
                                    else -> lastTargetMs
                                }
                                val zoomSpan = (durationMs / 18L).coerceIn(6_000L, 20_000L)
                                val fingerFrac = (latestFingerX / stripWidthPx).coerceIn(0.08f, 0.92f)
                                var s = (anchorMs - (fingerFrac * zoomSpan).toLong())
                                    .coerceIn(0L, (durationMs - zoomSpan).coerceAtLeast(0L))
                                val e = (s + zoomSpan).coerceAtMost(durationMs)
                                s = (e - zoomSpan).coerceAtLeast(0L)

                                viewStartMs = s
                                viewEndMs = e
                                enteredHoldZoom = true
                                isZoomed = true
                                activeHandleX = latestFingerX
                                activeTimeMs = anchorMs
                                haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                                onSeek(anchorMs, true)
                            }
                        }

                        scheduleHoldZoom()

                        // Edge auto-pan loop while dragging in zoomed precision mode
                        edgePanJob = scope.launch {
                            while (true) {
                                delay(40L)
                                if (!curZoomed || wasPinching) continue
                                val edgeZone = stripWidthPx * 0.11f
                                val span = (curViewEnd - curViewStart).coerceAtLeast(1000L)
                                val panStep = (span / 32L).coerceAtLeast(35L)
                                var shifted = false
                                if (latestFingerX < edgeZone && curViewStart > 0L) {
                                    val ns = (curViewStart - panStep).coerceAtLeast(0L)
                                    viewStartMs = ns
                                    viewEndMs = (ns + span).coerceAtMost(durationMs)
                                    shifted = true
                                } else if (latestFingerX > stripWidthPx - edgeZone && curViewEnd < durationMs) {
                                    val ne = (curViewEnd + panStep).coerceAtMost(durationMs)
                                    viewEndMs = ne
                                    viewStartMs = (ne - span).coerceAtLeast(0L)
                                    shifted = true
                                }
                                if (shifted) {
                                    val ms = xToMs(latestFingerX)
                                    when (dragTarget) {
                                        1 -> {
                                            if (!undoRecordedForDrag) {
                                                onTrimHandleDragStart()
                                                undoRecordedForDrag = true
                                            }
                                            val c = ms.coerceIn(0L, (curSelEnd - 200L).coerceAtLeast(0L))
                                            onUpdateSelection(c, curSelEnd)
                                            lastTargetMs = c
                                        }
                                        2 -> {
                                            if (!undoRecordedForDrag) {
                                                onTrimHandleDragStart()
                                                undoRecordedForDrag = true
                                            }
                                            val c = ms.coerceIn((curSelStart + 200L).coerceAtMost(durationMs), durationMs)
                                            onUpdateSelection(curSelStart, c)
                                            lastTargetMs = c
                                        }
                                        else -> lastTargetMs = ms
                                    }
                                    activeTimeMs = lastTargetMs
                                    onSeek(lastTargetMs, true)
                                }
                            }
                        }

                        while (true) {
                            val event = awaitPointerEvent()
                            val pressed = event.changes.filter { it.pressed }
                            if (pressed.isEmpty()) break

                            // Two-finger Pinch-to-Zoom & Pan on Timeline (One UI 6/7 Gallery style!)
                            if (pressed.size >= 2 && durationMs > 4_000L) {
                                if (!wasPinching) {
                                    wasPinching = true
                                    holdJob?.cancel()
                                    isDragging = false
                                    activeDragTarget = -1
                                }
                                val zoom = event.calculateZoom()
                                val pan = event.calculatePan()
                                val centroid = event.calculateCentroid(useCurrent = true)
                                if (abs(zoom - 1f) > 0.004f || abs(pan.x) > 0.5f) {
                                    val oldSpan = (curViewEnd - curViewStart).coerceAtLeast(1000L)
                                    val minSpan = (durationMs / 25L).coerceIn(2_000L, 6_000L).coerceAtMost(durationMs)
                                    val newSpan = (oldSpan / zoom.coerceIn(0.6f, 1.6f)).toLong().coerceIn(minSpan, durationMs)
                                    val anchorFrac = (centroid.x / stripWidthPx).coerceIn(0f, 1f)
                                    val focusMs = curViewStart + (anchorFrac * oldSpan).toLong()
                                    val panMs = -(pan.x / stripWidthPx * newSpan).toLong()
                                    val newStart = (focusMs - (anchorFrac * newSpan).toLong() + panMs)
                                        .coerceIn(0L, (durationMs - newSpan).coerceAtLeast(0L))
                                    val newEnd = (newStart + newSpan).coerceAtMost(durationMs)
                                    viewStartMs = newStart
                                    viewEndMs = newEnd
                                    val zoomedNow = newSpan < (durationMs * 0.96f).toLong()
                                    isZoomed = zoomedNow
                                    isPinchZoomed = zoomedNow
                                }
                                pressed.forEach { if (it.positionChanged()) it.consume() }
                                continue
                            }

                            if (wasPinching) continue

                            val change = event.changes.firstOrNull { it.id == down.id } ?: break
                            if (!change.pressed) break

                            if (change.positionChanged()) {
                                change.consume()
                                val px = change.position.x.coerceIn(0f, stripWidthPx)
                                latestFingerX = px

                                // Movement > 4dp resets hold-to-zoom timer so normal dragging never accidentally zooms
                                if (!curZoomed && abs(px - holdAnchorX) > with(density) { 4.dp.toPx() }) {
                                    holdAnchorX = px
                                    scheduleHoldZoom()
                                }

                                val ms = xToMs(px)
                                when (dragTarget) {
                                    1 -> {
                                        if (!undoRecordedForDrag) {
                                            onTrimHandleDragStart()
                                            undoRecordedForDrag = true
                                        }
                                        val clamped = ms.coerceIn(0L, (curSelEnd - 200L).coerceAtLeast(0L))
                                        onUpdateSelection(clamped, curSelEnd)
                                        lastTargetMs = clamped
                                    }
                                    2 -> {
                                        if (!undoRecordedForDrag) {
                                            onTrimHandleDragStart()
                                            undoRecordedForDrag = true
                                        }
                                        val clamped = ms.coerceIn((curSelStart + 200L).coerceAtMost(durationMs), durationMs)
                                        onUpdateSelection(curSelStart, clamped)
                                        lastTargetMs = clamped
                                    }
                                    else -> {
                                        lastTargetMs = ms
                                    }
                                }
                                activeHandleX = msToX(lastTargetMs)
                                activeTimeMs = lastTargetMs

                                // Instant live preview! Coarse = fast CLOSEST_SYNC (~15ms), Zoomed = EXACT frame-by-frame!
                                onSeek(lastTargetMs, curZoomed)
                            }
                        }

                        // Release -> render 100% exact frame & return smoothly if entered via temporary Hold-to-Zoom
                        holdJob?.cancel()
                        edgePanJob?.cancel()
                        if (!wasPinching) {
                            onSeek(lastTargetMs, true)
                        }
                        if (enteredHoldZoom && !curPinchZoomed) {
                            isZoomed = false
                        }
                        isDragging = false
                        activeDragTarget = -1
                    }
                }
        ) {
            // 1. Filmstrip Thumbnails — ALWAYS crisp, NEVER horizontally stretched!
            // During the ~200ms initial zoom decode, shows a clean subtle filmstrip placeholder instead of a 45x smear,
            // then pops in crisp unstretched local frames immediately!
            val hasZoomTiles = isZoomed && zoomedThumbs.isNotEmpty()
            val activeThumbs = when {
                !isZoomed -> state.thumbnails
                hasZoomTiles -> zoomedThumbs
                else -> emptyList()
            }

            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(horizontal = sideMarginDp, vertical = 4.dp)
                    .clip(RoundedCornerShape(if (isZoomed) 0.dp else 8.dp))
                    .clipToBounds()
            ) {
                if (activeThumbs.isNotEmpty()) {
                    Row(modifier = Modifier.fillMaxSize()) {
                        activeThumbs.forEach { bmp ->
                            Image(
                                bitmap = bmp.asImageBitmap(),
                                contentDescription = null,
                                contentScale = ContentScale.Crop,
                                modifier = Modifier.weight(1f).fillMaxHeight()
                            )
                        }
                    }
                } else {
                    Box(Modifier.fillMaxSize().background(EditorColors.CardElevated))
                }
            }

            // 2. Clean Galaxy Gallery Bracket, Discarded Shading, Handles & Playhead
            Canvas(modifier = Modifier.fillMaxSize()) {
                val w = size.width
                val h = size.height
                val padX = sideMarginPx
                val usableW = (w - padX * 2f).coerceAtLeast(1f)
                val topY = 4.dp.toPx()
                val botY = h - 4.dp.toPx()
                val barH = botY - topY

                fun msToX(ms: Long): Float =
                    padX + ((ms - viewStartMs).toFloat() / viewSpanMs.toFloat()) * usableW

                // Discarded segments tint + cut line (shown cleanly in multi-segment mode)
                if (!state.isDirectTrimMode) {
                    for (seg in state.segments) {
                        val x0 = msToX(seg.startMs).coerceIn(padX, w - padX)
                        val x1 = msToX(seg.endMs).coerceIn(padX, w - padX)
                        if (x1 <= x0) continue
                        if (!seg.keep) {
                            drawRect(Color(0xC8100406), Offset(x0, topY), Size(x1 - x0, barH))
                            drawLine(EditorColors.DiscardRed, Offset(x0, topY + barH / 2f), Offset(x1, topY + barH / 2f), 3.dp.toPx())
                        } else if (seg.startMs > 0L && seg.startMs in viewStartMs..viewEndMs) {
                            drawLine(EditorColors.KeepGreen, Offset(x0, topY), Offset(x0, botY), 2.dp.toPx())
                        }
                    }
                }

                val sx0Raw = msToX(state.selectionStartMs)
                val sx1Raw = msToX(state.selectionEndMs)
                val sx0 = sx0Raw.coerceIn(padX, w - padX)
                val sx1 = sx1Raw.coerceIn(padX, w - padX)

                // Dark veil outside selected region (stronger in direct-trim mode, subtle in multi-segment mode so kept segments stay clear)
                val veilColor = if (state.isDirectTrimMode) Color(0xAA000000) else Color(0x55000000)
                if (sx0 > padX) drawRect(veilColor, Offset(padX, topY), Size(sx0 - padX, barH))
                if (sx1 < w - padX) drawRect(veilColor, Offset(sx1, topY), Size((w - padX) - sx1, barH))

                // Crisp Galaxy-style Yellow Trim Frame
                val frameColor = EditorColors.TrimYellow
                val railH = 3.5.dp.toPx()
                drawRect(frameColor, Offset(sx0, topY), Size((sx1 - sx0).coerceAtLeast(1f), railH))
                drawRect(frameColor, Offset(sx0, botY - railH), Size((sx1 - sx0).coerceAtLeast(1f), railH))

                // Crisp 0.5s / 1s ruler ticks when zoomed in
                if (isZoomed) {
                    val stepMs = if (viewSpanMs <= 8_000L) 500L else 1000L
                    var t = ((viewStartMs / stepMs) + 1) * stepMs
                    while (t < viewEndMs) {
                        val tx = msToX(t)
                        val isSec = (t % 1000L == 0L)
                        drawLine(
                            color = Color.White.copy(alpha = if (isSec) 0.85f else 0.40f),
                            start = Offset(tx, botY - (if (isSec) 10.dp.toPx() else 5.dp.toPx())),
                            end = Offset(tx, botY),
                            strokeWidth = if (isSec) 2.dp.toPx() else 1.2.dp.toPx()
                        )
                        t += stepMs
                    }
                }

                // Tactile Left & Right Handles (widen & brighten subtly while grabbed, just like Galaxy Gallery!)
                fun drawHandle(edgeX: Float, isLeft: Boolean, isActive: Boolean) {
                    val hw = if (isActive) handleVisualW * 1.18f else handleVisualW
                    val hx = if (isLeft) (edgeX - hw).coerceIn(0f, w - hw)
                    else edgeX.coerceIn(0f, w - hw)
                    drawRoundRect(
                        color = if (isActive) Color(0xFFFFE066) else frameColor,
                        topLeft = Offset(hx, topY),
                        size = Size(hw, barH),
                        cornerRadius = CornerRadius(6.dp.toPx(), 6.dp.toPx())
                    )
                    // Single crisp vertical grip line inside handle (Galaxy Gallery style)
                    val gx = hx + hw / 2f
                    drawLine(
                        color = Color(0xFF1A1A1A),
                        start = Offset(gx, topY + barH * 0.28f),
                        end = Offset(gx, topY + barH * 0.72f),
                        strokeWidth = 2.2.dp.toPx()
                    )
                }

                if (state.selectionStartMs in viewStartMs..viewEndMs) {
                    drawHandle(sx0Raw, isLeft = true, isActive = activeDragTarget == 1)
                }
                if (state.selectionEndMs in viewStartMs..viewEndMs) {
                    drawHandle(sx1Raw, isLeft = false, isActive = activeDragTarget == 2)
                }

                // Crisp White Playhead Line (extends slightly above & below filmstrip like Galaxy Gallery!)
                if (state.playheadMs in viewStartMs..viewEndMs) {
                    val px = msToX(state.playheadMs)
                    drawLine(Color.Black.copy(alpha = 0.55f), Offset(px, 0f), Offset(px, h), 5.dp.toPx())
                    drawLine(Color.White, Offset(px, 1.dp.toPx()), Offset(px, h - 1.dp.toPx()), 2.5.dp.toPx())
                }
            }
        }

        Spacer(Modifier.height(10.dp))

        // Clean Galaxy One UI Action Bar (simple outer trim needs zero buttons; split/cut right at fingertips)
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 14.dp)
                .horizontalScroll(rememberScrollState()),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            TimelineActionPill(
                icon = Icons.AutoMirrored.Rounded.CallSplit,
                label = "분할",
                tint = EditorColors.TextPrimary,
                onClick = onSplitAtPlayhead
            )
            TimelineActionPill(
                icon = Icons.Rounded.ContentCut,
                label = "선택 구간 삭제",
                tint = EditorColors.DiscardRed,
                onClick = onCutAndSplice
            )
            if (!state.isDirectTrimMode) {
                TimelineActionPill(
                    icon = Icons.Rounded.DeleteSweep,
                    label = "선택만 남기기",
                    tint = EditorColors.OneUiBlue,
                    onClick = onKeepSelectedOnly
                )
                TimelineActionPill(
                    icon = Icons.Rounded.AddCircleOutline,
                    label = "유지 추가",
                    tint = EditorColors.KeepGreen,
                    onClick = onAddKeepSelection
                )
            }
            if (state.hasTimelineEdits || !state.isDirectTrimMode) {
                TimelineActionPill(
                    icon = Icons.Rounded.RestartAlt,
                    label = "초기화",
                    tint = EditorColors.TextSecondary,
                    onClick = onResetTimeline
                )
            }
        }

        if (!state.isDirectTrimMode && state.segments.size > 1) {
            Spacer(Modifier.height(8.dp))
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 14.dp)
                    .horizontalScroll(rememberScrollState()),
                horizontalArrangement = Arrangement.spacedBy(6.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text("구간 탭(유지/삭제):", color = EditorColors.TextMuted, fontSize = 11.sp)
                state.segments.forEachIndexed { idx, seg ->
                    SegmentChip(index = idx + 1, seg = seg, onClick = { onToggleSegment(seg.id) })
                }
            }
        }
    }
}

fun formatPreciseTimeMs(ms: Long): String {
    val safe = ms.coerceAtLeast(0L)
    val totalSec = safe / 1000L
    val cs = (safe % 1000L) / 10L
    val h = totalSec / 3600
    val m = (totalSec % 3600) / 60
    val s = totalSec % 60
    return if (h > 0) "%d:%02d:%02d.%02d".format(h, m, s, cs) else "%02d:%02d.%02d".format(m, s, cs)
}

@Composable
private fun TimelineActionPill(
    icon: androidx.compose.ui.graphics.vector.ImageVector,
    label: String,
    tint: Color,
    onClick: () -> Unit
) {
    Row(
        modifier = Modifier
            .clip(RoundedCornerShape(20.dp))
            .background(EditorColors.CardElevated)
            .clickable(onClick = onClick)
            .padding(horizontal = 12.dp, vertical = 8.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Icon(icon, contentDescription = null, tint = tint, modifier = Modifier.size(16.dp))
        Spacer(Modifier.width(6.dp))
        Text(label, color = EditorColors.TextPrimary, fontSize = 12.sp, fontWeight = FontWeight.Medium)
    }
}

@Composable
private fun SegmentChip(index: Int, seg: TimelineSegment, onClick: () -> Unit) {
    val borderCol = if (seg.keep) EditorColors.KeepGreen else EditorColors.DiscardRed.copy(alpha = 0.6f)
    val bgCol = if (seg.keep) EditorColors.KeepGreen.copy(alpha = 0.14f) else EditorColors.DiscardRed.copy(alpha = 0.12f)
    Row(
        modifier = Modifier
            .clip(RoundedCornerShape(14.dp))
            .background(bgCol)
            .border(1.dp, borderCol, RoundedCornerShape(14.dp))
            .clickable(onClick = onClick)
            .padding(horizontal = 9.dp, vertical = 4.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Text(
            text = "#$index ${formatTimeMs(seg.startMs)}-${formatTimeMs(seg.endMs)} ${if (seg.keep) "유지" else "버림"}",
            color = if (seg.keep) EditorColors.KeepGreen else EditorColors.DiscardRed,
            fontSize = 11.sp,
            fontWeight = FontWeight.Medium
        )
    }
}
