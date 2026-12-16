package com.collector.videoeditor.ui

import com.collector.videoeditor.engine.SoftWatermarkMask
import com.collector.videoeditor.model.TimelineSegment
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.concurrent.atomic.AtomicLong

class TimelineSplitAndSoftMaskTest {

    @Test
    fun splitUsesControlBarHandles_notPlayhead_whenHandlesMoved() {
        val ids = AtomicLong(10L)
        val base = listOf(TimelineSegment(1L, 0L, 60_000L, keep = true))

        // Left trim handle moved to 15s, right at 60s, while playback bar sits at 32s
        val result = TimelineSplitLogic.computeSplitSegments(
            baseSegments = base,
            durationMs = 60_000L,
            selectionStartMs = 15_000L,
            selectionEndMs = 60_000L,
            playheadMs = 32_000L,
            nextId = { ids.getAndIncrement() }
        )

        assertNotNull(result)
        assertEquals(2, result!!.size)
        assertEquals(0L, result[0].startMs)
        assertEquals(15_000L, result[0].endMs)
        assertTrue(result[0].keep)
        assertEquals(15_000L, result[1].startMs)
        assertEquals(60_000L, result[1].endMs)
        assertTrue(result[1].keep)
    }

    @Test
    fun splitUsesBothControlBarHandles_ignoringPlayheadInBetween() {
        val ids = AtomicLong(10L)
        val base = listOf(TimelineSegment(1L, 0L, 60_000L, keep = true))

        // Both trim handles at [10s..40s], playhead at 25s
        val result = TimelineSplitLogic.computeSplitSegments(
            baseSegments = base,
            durationMs = 60_000L,
            selectionStartMs = 10_000L,
            selectionEndMs = 40_000L,
            playheadMs = 25_000L,
            nextId = { ids.getAndIncrement() }
        )

        assertNotNull(result)
        assertEquals(3, result!!.size)
        assertEquals(0L to 10_000L, result[0].startMs to result[0].endMs)
        assertEquals(10_000L to 40_000L, result[1].startMs to result[1].endMs)
        assertEquals(40_000L to 60_000L, result[2].startMs to result[2].endMs)
        assertTrue(result.all { it.keep })

        // Repeated click without moving handles must NOT accidentally split at playhead 25s
        val second = TimelineSplitLogic.computeSplitSegments(
            baseSegments = result,
            durationMs = 60_000L,
            selectionStartMs = 10_000L,
            selectionEndMs = 40_000L,
            playheadMs = 25_000L,
            nextId = { ids.getAndIncrement() }
        )
        assertNull(second)
    }

    @Test
    fun splitFallsBackToPlayhead_onlyWhenHandlesUntouchedAtFullEdges() {
        val ids = AtomicLong(10L)
        val base = listOf(TimelineSegment(1L, 0L, 60_000L, keep = true))

        val result = TimelineSplitLogic.computeSplitSegments(
            baseSegments = base,
            durationMs = 60_000L,
            selectionStartMs = 0L,
            selectionEndMs = 60_000L,
            playheadMs = 22_000L,
            nextId = { ids.getAndIncrement() }
        )

        assertNotNull(result)
        assertEquals(2, result!!.size)
        assertEquals(0L to 22_000L, result[0].startMs to result[0].endMs)
        assertEquals(22_000L to 60_000L, result[1].startMs to result[1].endMs)
    }

    @Test
    fun softRoundedRectMask_hasFullCore_roundedCorners_andSmoothMonotonicFeather() {
        val roiW = 260
        val roiH = 140
        val boxL = 40
        val boxT = 40
        val boxW = 180
        val boxH = 60
        val bin = ByteArray(roiW * roiH)
        val fea = ByteArray(roiW * roiH)

        SoftWatermarkMask.buildSoftRoundedRectMasks(
            roiW = roiW,
            roiH = roiH,
            boxLeft = boxL,
            boxTop = boxT,
            boxW = boxW,
            boxH = boxH,
            frameMaxDim = 1920,
            outBinaryMask = bin,
            outFeatherMask = fea
        )

        fun bAt(x: Int, y: Int) = bin[y * roiW + x].toInt() and 0xFF
        fun fAt(x: Int, y: Int) = fea[y * roiW + x].toInt() and 0xFF

        // Center of box is 100% opaque
        assertEquals(255, bAt(boxL + boxW / 2, boxT + boxH / 2))
        assertEquals(255, fAt(boxL + boxW / 2, boxT + boxH / 2))

        // Sharp outer corner of raw rectangle is rounded (not binary 255), yet smoothly feathered
        assertEquals(0, bAt(boxL, boxT))
        assertTrue("Rounded corner tip should still be softly feathered", fAt(boxL, boxT) in 120..254)

        // Stepping outward from top center edge produces strictly monotonic smooth feather decay to 0
        val cx = boxL + boxW / 2
        var prev = fAt(cx, boxT)
        assertEquals(255, prev)
        var sawIntermediate = false
        for (dy in 1..30) {
            val cur = fAt(cx, boxT - dy)
            assertTrue("Feather must be non-increasing outward at dy=$dy ($cur <= $prev)", cur <= prev)
            if (cur in 1..254) sawIntermediate = true
            prev = cur
        }
        assertTrue("Feather must include smooth intermediate alpha values", sawIntermediate)
        assertEquals("Far outside feather must decay completely to 0", 0, fAt(cx, 2))
    }
}
