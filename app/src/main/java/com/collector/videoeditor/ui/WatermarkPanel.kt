package com.collector.videoeditor.ui

import androidx.compose.foundation.Canvas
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
import androidx.compose.material.icons.rounded.Add
import androidx.compose.material.icons.rounded.AutoFixHigh
import androidx.compose.material.icons.rounded.Check
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.CropFree
import androidx.compose.material.icons.rounded.EditLocationAlt
import androidx.compose.material.icons.rounded.Visibility
import androidx.compose.material.icons.rounded.VisibilityOff
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.input.pointer.positionChanged
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.collector.videoeditor.model.CropRect
import com.collector.videoeditor.model.RemovalMode
import com.collector.videoeditor.model.WatermarkTrack
import com.collector.videoeditor.ui.theme.EditorColors
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.roundToInt

/**
 * Interactive zoomable (1x..6x pinch-to-zoom & pan) fixed-region watermark box editor overlay.
 */
@Composable
fun WatermarkOverlayCanvas(
    tracks: List<WatermarkTrack>,
    selectedTrackId: Long?,
    playheadMs: Long,
    isDrawing: Boolean,
    manualBoxRect: CropRect,
    zoomScale: Float,
    panX: Float,
    panY: Float,
    onZoomPanChange: (Float, Float, Float) -> Unit,
    onManualBoxChange: (CropRect) -> Unit,
    modifier: Modifier = Modifier
) {
    var boxW by remember { mutableFloatStateOf(1f) }
    var boxH by remember { mutableFloatStateOf(1f) }
    val curRect by rememberUpdatedState(manualBoxRect)
    val curScale by rememberUpdatedState(zoomScale)
    val curPanX by rememberUpdatedState(panX)
    val curPanY by rememberUpdatedState(panY)

    Box(
        modifier = modifier
            .onSizeChanged {
                boxW = it.width.toFloat().coerceAtLeast(1f)
                boxH = it.height.toFloat().coerceAtLeast(1f)
            }
            .then(
                if (isDrawing) {
                    Modifier.pointerInput(Unit) {
                        awaitEachGesture {
                            val down = awaitFirstDown(requireUnconsumed = false)

                            fun normToScreenX(nx: Float): Float =
                                boxW * 0.5f + (nx - 0.5f) * boxW * curScale + curPanX
                            fun normToScreenY(ny: Float): Float =
                                boxH * 0.5f + (ny - 0.5f) * boxH * curScale + curPanY
                            fun screenToNormX(sx: Float): Float =
                                ((sx - curPanX - boxW * 0.5f) / (boxW * curScale).coerceAtLeast(1f) + 0.5f).coerceIn(0f, 1f)
                            fun screenToNormY(sy: Float): Float =
                                ((sy - curPanY - boxH * 0.5f) / (boxH * curScale).coerceAtLeast(1f) + 0.5f).coerceIn(0f, 1f)

                            val initialBox = curRect
                            val downTimeMs = System.currentTimeMillis()
                            val lPx = normToScreenX(initialBox.left)
                            val tPx = normToScreenY(initialBox.top)
                            val rPx = normToScreenX(initialBox.right)
                            val bPx = normToScreenY(initialBox.bottom)
                            val cornerR = 54f

                            val dTL = hypot(down.position.x - lPx, down.position.y - tPx)
                            val dTR = hypot(down.position.x - rPx, down.position.y - tPx)
                            val dBL = hypot(down.position.x - lPx, down.position.y - bPx)
                            val dBR = hypot(down.position.x - rPx, down.position.y - bPx)
                            val minCorner = minOf(dTL, dTR, dBL, dBR)

                            // NEVER collapse/redraw the box when touching outside it!
                            // Touching outside the box pans the zoomed view (or waits for a 2nd finger to pinch-zoom).
                            val activeHandle = when {
                                minCorner <= cornerR -> when (minCorner) {
                                    dTL -> 1
                                    dTR -> 2
                                    dBL -> 3
                                    else -> 4
                                }
                                down.position.x in (lPx - 18f)..(rPx + 18f) &&
                                    down.position.y in (tPx - 18f)..(bPx + 18f) -> 5
                                else -> 6 // Pan when zoomed in; never alter box!
                            }

                            var lastSinglePos = down.position
                            var totalSingleMove = 0f
                            var boxMutated = false
                            var wasPinching = false

                            while (true) {
                                val event = awaitPointerEvent()
                                val pressed = event.changes.filter { it.pressed }
                                if (pressed.isEmpty()) break

                                if (pressed.size >= 2) {
                                    // If a 2nd finger landed right after the 1st finger started a pinch,
                                    // restore the box cleanly so pinch-zoom NEVER jumps or shrinks the selection!
                                    if (!wasPinching && boxMutated && (System.currentTimeMillis() - downTimeMs) < 250L) {
                                        onManualBoxChange(initialBox)
                                        boxMutated = false
                                    }
                                    wasPinching = true
                                    val zoom = event.calculateZoom()
                                    val pan = event.calculatePan()
                                    val centroid = event.calculateCentroid(useCurrent = true)
                                    if (abs(zoom - 1f) > 0.002f || pan.getDistance() > 0.5f) {
                                        val sOld = curScale
                                        val sNew = (sOld * zoom).coerceIn(1f, 6f)
                                        val ratio = sNew / sOld
                                        val cx = centroid.x - boxW * 0.5f
                                        val cy = centroid.y - boxH * 0.5f
                                        val rawTx = cx - (cx - curPanX) * ratio + pan.x
                                        val rawTy = cy - (cy - curPanY) * ratio + pan.y
                                        val maxTx = boxW * (sNew - 1f) * 0.5f
                                        val maxTy = boxH * (sNew - 1f) * 0.5f
                                        onZoomPanChange(
                                            sNew,
                                            rawTx.coerceIn(-maxTx, maxTx),
                                            rawTy.coerceIn(-maxTy, maxTy)
                                        )
                                    }
                                    pressed.forEach { if (it.positionChanged()) it.consume() }
                                } else if (!wasPinching) {
                                    val change = pressed.first()
                                    val delta = change.position - lastSinglePos
                                    lastSinglePos = change.position
                                    val dist = delta.getDistance()
                                    if (dist > 0.5f) {
                                        totalSingleMove += dist
                                        change.consume()
                                        if (activeHandle == 6) {
                                            if (curScale > 1.02f) {
                                                val maxTx = boxW * (curScale - 1f) * 0.5f
                                                val maxTy = boxH * (curScale - 1f) * 0.5f
                                                onZoomPanChange(
                                                    curScale,
                                                    (curPanX + delta.x).coerceIn(-maxTx, maxTx),
                                                    (curPanY + delta.y).coerceIn(-maxTy, maxTy)
                                                )
                                            }
                                        } else if (totalSingleMove > 10f) {
                                            val dnx = delta.x / (boxW * curScale).coerceAtLeast(1f)
                                            val dny = delta.y / (boxH * curScale).coerceAtLeast(1f)
                                            val minW = 0.015f
                                            val minH = 0.012f
                                            var l = curRect.left
                                            var t = curRect.top
                                            var r = curRect.right
                                            var b = curRect.bottom

                                            when (activeHandle) {
                                                1 -> {
                                                    l = (l + dnx).coerceIn(0f, r - minW)
                                                    t = (t + dny).coerceIn(0f, b - minH)
                                                }
                                                2 -> {
                                                    r = (r + dnx).coerceIn(l + minW, 1f)
                                                    t = (t + dny).coerceIn(0f, b - minH)
                                                }
                                                3 -> {
                                                    l = (l + dnx).coerceIn(0f, r - minW)
                                                    b = (b + dny).coerceIn(t + minH, 1f)
                                                }
                                                4 -> {
                                                    r = (r + dnx).coerceIn(l + minW, 1f)
                                                    b = (b + dny).coerceIn(t + minH, 1f)
                                                }
                                                5 -> {
                                                    val w = r - l
                                                    val h = b - t
                                                    l = (l + dnx).coerceIn(0f, 1f - w)
                                                    t = (t + dny).coerceIn(0f, 1f - h)
                                                    r = l + w
                                                    b = t + h
                                                }
                                            }
                                            boxMutated = true
                                            onManualBoxChange(CropRect(l, t, r, b))
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else Modifier
            )
    ) {
        Canvas(modifier = Modifier.fillMaxSize()) {
            fun nxToX(nx: Float) = size.width * 0.5f + (nx - 0.5f) * size.width * zoomScale + panX
            fun nyToY(ny: Float) = size.height * 0.5f + (ny - 0.5f) * size.height * zoomScale + panY

            for (track in tracks) {
                val pos = track.positionAt(playheadMs) ?: continue
                val x = nxToX(pos.first)
                val y = nyToY(pos.second)
                val w = track.normW * size.width * zoomScale
                val h = track.normH * size.height * zoomScale
                val isSelected = track.id == selectedTrackId
                val color = if (isSelected) EditorColors.KeepGreen else EditorColors.OneUiBlue

                drawRect(color.copy(alpha = 0.10f), Offset(x, y), Size(w, h))
                drawRect(
                    color = color,
                    topLeft = Offset(x, y),
                    size = Size(w, h),
                    style = Stroke(
                        width = if (isSelected) 3.0f else 2.0f,
                        pathEffect = PathEffect.dashPathEffect(floatArrayOf(12f, 8f))
                    )
                )

                // Show tight detected watermark silhouette bounds inside the user's box when minimized!
                val sil = if (track.useSilhouetteMask) track.silhouetteMask else null
                if (sil != null) {
                    val sx = nxToX(sil.normX)
                    val sy = nyToY(sil.normY)
                    val sw = sil.normW * size.width * zoomScale
                    val sh = sil.normH * size.height * zoomScale
                    drawRect(
                        color = EditorColors.KeepGreen,
                        topLeft = Offset(sx, sy),
                        size = Size(sw, sh),
                        style = Stroke(width = 2.0f)
                    )
                }
            }

            if (isDrawing) {
                val l = nxToX(manualBoxRect.left)
                val t = nyToY(manualBoxRect.top)
                val r = nxToX(manualBoxRect.right)
                val b = nyToY(manualBoxRect.bottom)
                val w = (r - l).coerceAtLeast(1f)
                val h = (b - t).coerceAtLeast(1f)

                drawRect(EditorColors.TrimYellow.copy(alpha = 0.16f), Offset(l, t), Size(w, h))
                drawRect(EditorColors.TrimYellow, Offset(l, t), Size(w, h), style = Stroke(width = 3.5f))

                val rad = 11f
                drawCircle(EditorColors.TrimYellow, rad, Offset(l, t))
                drawCircle(EditorColors.TrimYellow, rad, Offset(r, t))
                drawCircle(EditorColors.TrimYellow, rad, Offset(l, b))
                drawCircle(EditorColors.TrimYellow, rad, Offset(r, b))
            }
        }
    }
}

/**
 * Clean, zero-AI Fixed-Region Watermark Masking Panel:
 * Instant 0ms region selection (with 1x-6x pinch zoom), multi-region support,
 * optional active time interval, and ultra-fast native blur/mosaic/ambient/solid masking.
 */
@Composable
fun WatermarkPanel(
    state: EditorUiState,
    onStartAddBox: () -> Unit,
    onStartEditBox: () -> Unit,
    onCancelBox: () -> Unit,
    onConfirmBox: () -> Unit,
    onToggleLivePreview: () -> Unit,
    onToggleBoxes: () -> Unit,
    onSelectTrack: (Long) -> Unit,
    onUpdateMode: (Long, RemovalMode) -> Unit,
    onUpdateMosaicSize: (Long, Int) -> Unit,
    onToggleSilhouetteMode: (Long) -> Unit,
    onApplyIntervalPreset: (Long, MaskIntervalPreset) -> Unit,
    onToggleEnabled: (Long) -> Unit,
    onDeleteTrack: (Long) -> Unit
) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .background(EditorColors.SurfaceDark)
            .padding(horizontal = 14.dp, vertical = 10.dp)
    ) {
        if (state.isDrawingWatermarkBox) {
            val isEditing = state.editingWatermarkId != null
            Text(
                text = if (isEditing) {
                    "두 손가락으로 확대해 노란 상자를 맞춘 뒤 적용하세요."
                } else {
                    "가릴 고정 워터마크 영역에 노란 상자를 맞추세요 (두 손가락 확대 가능)."
                },
                color = EditorColors.TrimYellow,
                fontSize = 11.sp
            )
            Spacer(Modifier.height(10.dp))
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                OutlinedButton(
                    onClick = onCancelBox,
                    shape = RoundedCornerShape(18.dp),
                    modifier = Modifier.weight(0.9f).height(42.dp)
                ) {
                    Text("취소", color = EditorColors.TextPrimary, fontSize = 13.sp)
                }
                Button(
                    onClick = onConfirmBox,
                    shape = RoundedCornerShape(18.dp),
                    colors = ButtonDefaults.buttonColors(containerColor = EditorColors.TrimYellow),
                    modifier = Modifier.weight(1.6f).height(42.dp)
                ) {
                    Icon(Icons.Rounded.Check, contentDescription = null, tint = Color.Black, modifier = Modifier.size(18.dp))
                    Spacer(Modifier.width(6.dp))
                    Text(
                        text = if (isEditing) "영역 수정 완료" else "고정 영역 추가",
                        color = Color.Black,
                        fontSize = 13.sp,
                        fontWeight = FontWeight.Bold
                    )
                }
            }
            return@Column
        }

        // Top Action Bar: Add Fixed Region + Live Preview + Box Visibility
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Button(
                onClick = onStartAddBox,
                shape = RoundedCornerShape(18.dp),
                colors = ButtonDefaults.buttonColors(containerColor = EditorColors.OneUiBlue),
                contentPadding = PaddingValues(horizontal = 14.dp, vertical = 8.dp),
                modifier = Modifier.weight(1.2f).height(42.dp)
            ) {
                Icon(
                    if (state.watermarks.isEmpty()) Icons.Rounded.CropFree else Icons.Rounded.Add,
                    contentDescription = null,
                    tint = Color.White,
                    modifier = Modifier.size(18.dp)
                )
                Spacer(Modifier.width(6.dp))
                Text(
                    text = if (state.watermarks.isEmpty()) "고정 영역 지정" else "영역 추가",
                    color = Color.White,
                    fontSize = 13.sp,
                    fontWeight = FontWeight.Bold,
                    maxLines = 1
                )
            }

            if (state.watermarks.isNotEmpty()) {
                val liveOn = state.liveRemovalPreviewEnabled
                Row(
                    modifier = Modifier
                        .weight(1f)
                        .height(42.dp)
                        .clip(RoundedCornerShape(18.dp))
                        .background(if (liveOn) EditorColors.KeepGreen.copy(alpha = 0.16f) else EditorColors.CardElevated)
                        .border(
                            1.dp,
                            if (liveOn) EditorColors.KeepGreen else EditorColors.Divider,
                            RoundedCornerShape(18.dp)
                        )
                        .clickable { onToggleLivePreview() }
                        .padding(horizontal = 10.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.Center
                ) {
                    Icon(
                        if (liveOn) Icons.Rounded.Visibility else Icons.Rounded.VisibilityOff,
                        contentDescription = null,
                        tint = if (liveOn) EditorColors.KeepGreen else EditorColors.TextMuted,
                        modifier = Modifier.size(16.dp)
                    )
                    Spacer(Modifier.width(5.dp))
                    Text(
                        text = if (liveOn) "미리보기 ON" else "미리보기 OFF",
                        color = if (liveOn) EditorColors.KeepGreen else EditorColors.TextSecondary,
                        fontSize = 12.sp,
                        fontWeight = FontWeight.SemiBold,
                        maxLines = 1
                    )
                }

                Box(
                    modifier = Modifier
                        .height(42.dp)
                        .clip(RoundedCornerShape(18.dp))
                        .background(EditorColors.CardElevated)
                        .border(1.dp, EditorColors.Divider, RoundedCornerShape(18.dp))
                        .clickable { onToggleBoxes() }
                        .padding(horizontal = 12.dp),
                    contentAlignment = Alignment.Center
                ) {
                    Text(
                        text = if (state.showTrackingBoxes) "박스 ON" else "박스 OFF",
                        color = if (state.showTrackingBoxes) EditorColors.TextPrimary else EditorColors.TextMuted,
                        fontSize = 11.sp,
                        fontWeight = FontWeight.SemiBold
                    )
                }
            }
        }

        if (state.watermarks.isEmpty()) {
            Spacer(Modifier.height(8.dp))
            Text(
                text = "고정 워터마크 영역을 지정하면 실시간 블러·모자이크·덮기로 빠르게 저장됩니다.",
                color = EditorColors.TextSecondary,
                fontSize = 11.sp
            )
            return@Column
        }

        Spacer(Modifier.height(10.dp))

        // Multi-Region Chips Row + Edit Box button
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .horizontalScroll(rememberScrollState()),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text(
                text = "목록(${state.watermarks.size})",
                color = EditorColors.TextMuted,
                fontSize = 11.sp,
                fontWeight = FontWeight.SemiBold
            )
            state.watermarks.forEachIndexed { idx, track ->
                val isSel = track.id == (state.selectedWatermarkId ?: state.watermarks.firstOrNull()?.id)
                val rangeTag = track.activeIntervals.firstOrNull()?.let {
                    "${formatTimeMs(it.startMs)}~${formatTimeMs(it.endMs)}"
                } ?: "전체"
                Row(
                    modifier = Modifier
                        .clip(RoundedCornerShape(16.dp))
                        .background(if (isSel) EditorColors.OneUiBlueSoft else EditorColors.CardElevated)
                        .border(
                            1.dp,
                            if (isSel) EditorColors.OneUiBlue else EditorColors.Divider,
                            RoundedCornerShape(16.dp)
                        )
                        .clickable { onSelectTrack(track.id) }
                        .padding(horizontal = 10.dp, vertical = 6.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Icon(
                        if (track.enabled) Icons.Rounded.Visibility else Icons.Rounded.VisibilityOff,
                        contentDescription = null,
                        tint = if (track.enabled) EditorColors.KeepGreen else EditorColors.TextMuted,
                        modifier = Modifier
                            .size(15.dp)
                            .clickable { onToggleEnabled(track.id) }
                    )
                    Spacer(Modifier.width(5.dp))
                    Text(
                        text = "#${idx + 1} $rangeTag",
                        color = if (track.enabled) EditorColors.TextPrimary else EditorColors.TextMuted,
                        fontSize = 11.sp,
                        fontWeight = FontWeight.SemiBold
                    )
                    Spacer(Modifier.width(6.dp))
                    Icon(
                        Icons.Rounded.Close,
                        contentDescription = "삭제",
                        tint = EditorColors.TextMuted,
                        modifier = Modifier
                            .size(14.dp)
                            .clickable { onDeleteTrack(track.id) }
                    )
                }
            }
        }

        val selected = state.watermarks.firstOrNull { it.id == state.selectedWatermarkId }
            ?: state.watermarks.firstOrNull()
        if (selected != null) {
            Spacer(Modifier.height(10.dp))

            // 4 Fast Native Masking Modes
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .horizontalScroll(rememberScrollState()),
                horizontalArrangement = Arrangement.spacedBy(6.dp)
            ) {
                RemovalMode.entries.forEach { mode ->
                    val isSel = selected.removalMode == mode
                    Box(
                        modifier = Modifier
                            .clip(RoundedCornerShape(12.dp))
                            .background(if (isSel) EditorColors.OneUiBlue else EditorColors.CardElevated)
                            .clickable { onUpdateMode(selected.id, mode) }
                            .padding(horizontal = 12.dp, vertical = 8.dp),
                        contentAlignment = Alignment.Center
                    ) {
                        Text(
                            text = mode.labelKo,
                            color = if (isSel) Color.White else EditorColors.TextSecondary,
                            fontSize = 12.sp,
                            fontWeight = if (isSel) FontWeight.Bold else FontWeight.Medium
                        )
                    }
                }
            }

            Spacer(Modifier.height(8.dp))

            // Secondary Row: Edit Position + Active Range Quick Presets (+ Mosaic size when Mosaic active)
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .horizontalScroll(rememberScrollState()),
                horizontalArrangement = Arrangement.spacedBy(6.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Row(
                    modifier = Modifier
                        .clip(RoundedCornerShape(10.dp))
                        .background(EditorColors.TrimYellow.copy(alpha = 0.14f))
                        .border(1.dp, EditorColors.TrimYellow.copy(alpha = 0.55f), RoundedCornerShape(10.dp))
                        .clickable { onStartEditBox() }
                        .padding(horizontal = 9.dp, vertical = 5.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Icon(Icons.Rounded.EditLocationAlt, contentDescription = null, tint = EditorColors.TrimYellow, modifier = Modifier.size(14.dp))
                    Spacer(Modifier.width(4.dp))
                    Text("위치 수정", color = EditorColors.TrimYellow, fontSize = 11.sp, fontWeight = FontWeight.Bold)
                }

                // Minimal-area Fixed Watermark Silhouette toggle (default ON) vs Full Rectangle
                val silOn = selected.useSilhouetteMask
                val silLabel = when {
                    !silOn -> "사각형 전체"
                    selected.isAnalyzingSilhouette -> "워터마크 감지 중..."
                    selected.silhouetteMask != null -> "워터마크만 (${(selected.silhouetteMask.coverageRatio * 100f).roundToInt()}%)"
                    else -> "워터마크만"
                }
                Row(
                    modifier = Modifier
                        .clip(RoundedCornerShape(10.dp))
                        .background(if (silOn) EditorColors.KeepGreen.copy(alpha = 0.16f) else EditorColors.CardElevated)
                        .border(
                            1.dp,
                            if (silOn) EditorColors.KeepGreen else EditorColors.Divider,
                            RoundedCornerShape(10.dp)
                        )
                        .clickable { onToggleSilhouetteMode(selected.id) }
                        .padding(horizontal = 9.dp, vertical = 5.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Icon(
                        Icons.Rounded.AutoFixHigh,
                        contentDescription = null,
                        tint = if (silOn) EditorColors.KeepGreen else EditorColors.TextMuted,
                        modifier = Modifier.size(13.dp)
                    )
                    Spacer(Modifier.width(4.dp))
                    Text(
                        text = silLabel,
                        color = if (silOn) EditorColors.KeepGreen else EditorColors.TextSecondary,
                        fontSize = 11.sp,
                        fontWeight = if (silOn) FontWeight.Bold else FontWeight.Medium
                    )
                }

                if (selected.removalMode == RemovalMode.MOSAIC) {
                    listOf(10 to "작게", 18 to "보통", 28 to "크게").forEach { (sz, lbl) ->
                        val isSel = selected.mosaicBlockSize == sz
                        Box(
                            modifier = Modifier
                                .clip(RoundedCornerShape(10.dp))
                                .background(if (isSel) EditorColors.OneUiBlueSoft else EditorColors.CardElevated)
                                .border(
                                    1.dp,
                                    if (isSel) EditorColors.OneUiBlue else EditorColors.Divider,
                                    RoundedCornerShape(10.dp)
                                )
                                .clickable { onUpdateMosaicSize(selected.id, sz) }
                                .padding(horizontal = 9.dp, vertical = 5.dp)
                        ) {
                            Text(
                                text = "모자이크 $lbl",
                                color = if (isSel) EditorColors.OneUiBlue else EditorColors.TextSecondary,
                                fontSize = 11.sp
                            )
                        }
                    }
                }

                val curIv = selected.activeIntervals.firstOrNull()
                listOf(
                    MaskIntervalPreset.ALL to "전체 구간",
                    MaskIntervalPreset.FROM_CURRENT to "현재~끝",
                    MaskIntervalPreset.UNTIL_CURRENT to "처음~현재"
                ).forEach { (preset, lbl) ->
                    val isSel = when (preset) {
                        MaskIntervalPreset.ALL -> curIv == null
                        MaskIntervalPreset.FROM_CURRENT -> curIv != null && curIv.startMs > 0L
                        MaskIntervalPreset.UNTIL_CURRENT -> curIv != null && curIv.startMs == 0L
                    }
                    Box(
                        modifier = Modifier
                            .clip(RoundedCornerShape(10.dp))
                            .background(if (isSel) EditorColors.OneUiBlueSoft else EditorColors.CardElevated)
                            .border(
                                1.dp,
                                if (isSel) EditorColors.OneUiBlue else EditorColors.Divider,
                                RoundedCornerShape(10.dp)
                            )
                            .clickable { onApplyIntervalPreset(selected.id, preset) }
                            .padding(horizontal = 9.dp, vertical = 5.dp)
                    ) {
                        Text(
                            text = lbl,
                            color = if (isSel) EditorColors.OneUiBlue else EditorColors.TextSecondary,
                            fontSize = 11.sp
                        )
                    }
                }
            }
        }
    }
}
