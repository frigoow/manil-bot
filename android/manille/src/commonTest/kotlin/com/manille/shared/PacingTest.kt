package com.manille.shared

import com.cardtable.platform.Storage
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue

private class FakeStorage(val files: MutableMap<String, String> = mutableMapOf()) : Storage {
    override fun read(name: String) = files[name]
    override fun write(name: String, text: String) { files[name] = text }
    override fun delete(name: String) { files.remove(name) }
    override fun exists(name: String) = name in files
    override fun rename(from: String, to: String): Boolean {
        val v = files.remove(from) ?: return false
        files[to] = v; return true
    }
}

class PacingTest {
    @Test fun defaultsAndRoundTrip() {
        val storage = FakeStorage()
        val store = PacingStore(storage)
        assertEquals(Pacing(), store.load())

        val custom = Pacing(botThinkMs = 2800L, trickHoldMs = 4500L, tapToClearTrick = true, glideScale = 2.5f)
        store.save(custom)
        assertEquals(custom, PacingStore(storage).load())
    }

    @Test fun clampsOutOfRangeValues() {
        val storage = FakeStorage(mutableMapOf(
            "pacing.json" to """{"botThinkMs":99999,"trickHoldMs":10,"tapToClearTrick":true,"glideScale":10.0}"""
        ))
        val loaded = PacingStore(storage).load()
        assertEquals(10_000L, loaded.botThinkMs)
        assertEquals(400L, loaded.trickHoldMs)
        assertTrue(loaded.tapToClearTrick)
        assertEquals(4f, loaded.glideScale)
    }

    @Test fun presetMatchingAndEffectiveTrickHold() {
        for (preset in PacePreset.entries) {
            assertEquals(preset, preset.pacing.matchingPreset())
        }
        val stepCustomHold = PacePreset.STEP_BY_STEP.pacing.copy(trickHoldMs = 6000L)
        assertEquals(PacePreset.STEP_BY_STEP, stepCustomHold.matchingPreset())

        val custom = Pacing(botThinkMs = 2200L, trickHoldMs = 1400L, tapToClearTrick = false, glideScale = 1f)
        assertNull(custom.matchingPreset())

        assertEquals(0L, Pacing(0L, 0L).effectiveTrickHoldMs(true))
        assertEquals(800L, Pacing(900L, 800L, false, 2.5f).effectiveTrickHoldMs(animations = false))
        assertEquals(1750L, Pacing(900L, 800L, false, 2.5f).effectiveTrickHoldMs(animations = true))
        assertFalse(PacePreset.NORMAL.pacing.tapToClearTrick)
    }
}
