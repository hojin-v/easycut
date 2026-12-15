package com.collector.videoeditor.engine

import com.collector.videoeditor.model.RemovalMode
import com.collector.videoeditor.model.TimeInterval
import com.collector.videoeditor.model.TimelineSegment
import com.collector.videoeditor.model.WatermarkSilhouetteMask
import com.collector.videoeditor.model.WatermarkTrack
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class WatermarkSilhouetteTest {

    @Test
    fun silhouetteRotationToCodedOrientation_mapsAllAnglesExactly() {
        // 4x2 display mask with a single active pixel at top-left (x=0, y=0)
        val bin = ByteArray(8)
        val fea = ByteArray(8)
        bin[0] = 255.toByte()
        fea[0] = 200.toByte()
        val mask = WatermarkSilhouetteMask(
            normX = 0.70f,
            normY = 0.10f,
            normW = 0.20f,
            normH = 0.10f,
            width = 4,
            height = 2,
            binaryMask = bin,
            featherMask = fea,
            coverageRatio = 0.125f
        )

        // 0 deg: unchanged
        val r0 = mask.toCodedOrientation(0)
        assertEquals(mask, r0)

        // 90 deg: display (nx, ny) -> coded (ny, 1 - nx - nw), size (nh, nw), pixel (0,0) -> (cx=0, cy=w-1=3)
        val r90 = mask.toCodedOrientation(90)
        assertEquals(0.10f, r90.normX, 1e-5f)
        assertEquals(0.10f, r90.normY, 1e-5f)
        assertEquals(0.10f, r90.normW, 1e-5f)
        assertEquals(0.20f, r90.normH, 1e-5f)
        assertEquals(2, r90.width)
        assertEquals(4, r90.height)
        assertEquals(255, r90.binaryMask[3 * 2 + 0].toInt() and 0xFF)
        assertEquals(200, r90.featherMask[3 * 2 + 0].toInt() and 0xFF)

        // 180 deg: display (0,0) -> coded bottom-right (w-1=3, h-1=1)
        val r180 = mask.toCodedOrientation(180)
        assertEquals(0.10f, r180.normX, 1e-5f)
        assertEquals(0.80f, r180.normY, 1e-5f)
        assertEquals(4, r180.width)
        assertEquals(2, r180.height)
        assertEquals(255, r180.binaryMask[1 * 4 + 3].toInt() and 0xFF)

        // 270 deg: display (0,0) -> coded top-right (cx=h-1=1, cy=0)
        val r270 = mask.toCodedOrientation(270)
        assertEquals(0.80f, r270.normX, 1e-5f)
        assertEquals(0.70f, r270.normY, 1e-5f)
        assertEquals(2, r270.width)
        assertEquals(4, r270.height)
        assertEquals(255, r270.binaryMask[0 * 2 + 1].toInt() and 0xFF)
    }

    @Test
    fun sampleTimestamps_anchorsReferenceFrameFirstAndRespectsActiveIntervals() {
        val track = WatermarkTrack(
            id = 1L,
            label = "TopRight",
            normX = 0.75f,
            normY = 0.04f,
            normW = 0.22f,
            normH = 0.12f,
            activeIntervals = listOf(TimeInterval(50_000L, 120_000L)),
            removalMode = RemovalMode.AMBIENT_COVER
        )
        val segs = listOf(
            TimelineSegment(1L, 0L, 40_000L, keep = false),
            TimelineSegment(2L, 40_000L, 100_000L, keep = true),
            TimelineSegment(3L, 100_000L, 120_000L, keep = false)
        )
        val ts = WatermarkSilhouetteExtractor.buildSampleTimestampsUs(
            durationMs = 120_000L,
            track = track,
            keptSegments = segs,
            referenceTimeMs = 65_000L
        )

        assertTrue("Should sample multiple distinct frames", ts.size >= 8)
        assertEquals("Frame 0 must be anchored at referenceTimeMs", 65_000_000L, ts[0])
        assertTrue(
            "All samples must lie inside kept x active intersection [50s..100s]",
            ts.all { it in 50_000_000L..100_000_000L }
        )
    }
}
