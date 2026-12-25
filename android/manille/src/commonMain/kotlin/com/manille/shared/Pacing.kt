package com.manille.shared

import com.cardtable.platform.JsonFiles
import com.cardtable.platform.Storage
import com.cardtable.platform.formatFixed
import com.cardtable.platform.optBoolean
import com.cardtable.platform.optLong
import com.cardtable.platform.prim
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.doubleOrNull
import kotlinx.serialization.json.put
import kotlin.math.abs
import kotlin.math.roundToLong

/**
 * How long the table waits:
 * - [botThinkMs]: minimum time each bot waits before playing a card
 * - [trickHoldMs]: how long a completed trick stays on the table before clearing
 * - [tapToClearTrick]: if true, a completed trick stays on the table until the player taps
 * - [glideScale]: multiplier for card glide/collect animations (1.0 = normal, 2.0 = twice as slow)
 */
data class Pacing(
    val botThinkMs: Long = 900L,
    val trickHoldMs: Long = 1400L,
    val tapToClearTrick: Boolean = false,
    val glideScale: Float = 1f,
) {
    /** Total trick hold time, extended when needed so slow card-sweep animations finish cleanly. */
    fun effectiveTrickHoldMs(animations: Boolean = true): Long {
        if (trickHoldMs <= 0L) return 0L
        if (!animations) return trickHoldMs
        val sweepMs = (BASE_COLLECT_MS * glideScale).roundToLong()
        return maxOf(trickHoldMs, sweepMs + 450L)
    }

    /** Matching preset, or null if individual settings were customized. */
    fun matchingPreset(): PacePreset? = PacePreset.entries.firstOrNull { preset ->
        val p = preset.pacing
        botThinkMs == p.botThinkMs &&
            tapToClearTrick == p.tapToClearTrick &&
            (tapToClearTrick || trickHoldMs == p.trickHoldMs) &&
            abs(glideScale - p.glideScale) < 0.01f
    }

    companion object {
        const val BASE_COLLECT_MS = 520L
        val BOT_DELAY_STEPS = listOf(400L, 900L, 1200L, 1600L, 2200L, 2800L, 3500L, 4500L, 6000L)
        val TRICK_HOLD_STEPS = listOf(800L, 1400L, 2000L, 2600L, 3500L, 4500L, 6000L, 8000L)
        val GLIDE_SCALES = listOf(1f, 1.5f, 2f, 2.5f)
    }
}

enum class PacePreset(val pacing: Pacing) {
    NORMAL(Pacing(botThinkMs = 900L, trickHoldMs = 1400L, tapToClearTrick = false, glideScale = 1f)),
    CALM(Pacing(botThinkMs = 1600L, trickHoldMs = 2600L, tapToClearTrick = false, glideScale = 1.5f)),
    SLOW(Pacing(botThinkMs = 2800L, trickHoldMs = 4500L, tapToClearTrick = false, glideScale = 2f)),
    STEP_BY_STEP(Pacing(botThinkMs = 2200L, trickHoldMs = 4000L, tapToClearTrick = true, glideScale = 2f)),
}

/** Formats milliseconds as seconds using the active language's decimal separator. */
internal fun formatSeconds(ms: Long): String = "${formatFixed(ms / 1000.0, 1)} s"

/** Persists the player's configurable [Pacing] settings in private storage. */
class PacingStore(storage: Storage) {
    private val files = JsonFiles(storage)

    fun load(): Pacing {
        val j = files.read(FILE) ?: return Pacing()
        val defaults = Pacing()
        val bot = j.optLong("botThinkMs", defaults.botThinkMs).coerceIn(0L, 10_000L)
        val hold = j.optLong("trickHoldMs", defaults.trickHoldMs).coerceIn(400L, 15_000L)
        val tap = j.optBoolean("tapToClearTrick", defaults.tapToClearTrick)
        val glide = j.prim("glideScale")?.let {
            it.doubleOrNull?.toFloat() ?: it.content.toFloatOrNull()
        }?.coerceIn(0.5f, 4f) ?: defaults.glideScale
        return Pacing(bot, hold, tap, glide)
    }

    fun save(pacing: Pacing) {
        runCatching {
            files.write(FILE, buildJsonObject {
                put("botThinkMs", pacing.botThinkMs)
                put("trickHoldMs", pacing.trickHoldMs)
                put("tapToClearTrick", pacing.tapToClearTrick)
                put("glideScale", pacing.glideScale.toDouble())
            })
        }
    }

    private companion object { const val FILE = "pacing.json" }
}
