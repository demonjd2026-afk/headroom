package dev.headroom.core

import kotlin.math.PI
import kotlin.math.exp
import kotlin.math.sin

/** Time-based motion for the model volume. Pure functions, so the timing is unit-tested. */
object Motion {
    /** One full pass of light: digits to heads in the first half, heads to the answer in the second. */
    const val CYCLE_SECONDS = 2.4f
    const val FLASH_SECONDS = 0.6f

    /** Position in the current cycle, 0 (start) to 1 (end). */
    fun phase(seconds: Float): Float {
        val p = (seconds / CYCLE_SECONDS) % 1f
        return if (p < 0f) p + 1f else p
    }

    /**
     * Position in the cycle for one of [count] heads. Each head starts a little after the previous one,
     * so the signal is seen flowing through the model instead of moving as a single clump.
     */
    fun phase(seconds: Float, index: Int, count: Int): Float {
        require(count > 0 && index in 0 until count) { "index out of range" }
        return phase(seconds + CYCLE_SECONDS * index / count)
    }

    /** How far a pulse has travelled from a digit to a head (0..1), or -1 when none is in flight. */
    fun readPulse(phase: Float): Float = if (phase < 0.5f) phase * 2f else -1f

    /** How far a pulse has travelled from a head to the answer (0..1), or -1 when none is in flight. */
    fun writePulse(phase: Float): Float = if (phase >= 0.5f) (phase - 0.5f) * 2f else -1f

    /** Exponential ease of [current] toward [target]; frame-rate independent. */
    fun approach(current: Float, target: Float, dtSeconds: Float, timeConstant: Float = 0.14f): Float {
        if (dtSeconds <= 0f) return current
        return current + (target - current) * (1f - exp(-dtSeconds / timeConstant))
    }

    /** Scale of an answer sphere [elapsed] seconds after its digit changed: one soft bump, then 1. */
    fun flashScale(elapsed: Float): Float =
        if (elapsed < 0f || elapsed >= FLASH_SECONDS) 1f else 1f + 0.6f * sin(PI.toFloat() * elapsed / FLASH_SECONDS)

    fun lerp(a: Vec3, b: Vec3, t: Float): Vec3 = a + (b - a) * t
}

/** Short synthesized interface sounds, so the app ships no audio files. */
object Tones {
    const val SAMPLE_RATE = 44_100

    data class Note(val hz: Float, val seconds: Float)

    /** Sine notes with a 4 ms attack and an exponential decay, as 16-bit mono PCM. */
    fun render(notes: List<Note>, volume: Float = 0.3f): ShortArray {
        require(notes.isNotEmpty()) { "need at least one note" }
        require(notes.all { it.hz in 20f..8000f && it.seconds in 0.01f..2f }) { "note out of range" }
        require(volume in 0f..1f) { "volume out of range" }
        val lengths = notes.map { (it.seconds * SAMPLE_RATE).toInt() }
        val out = ShortArray(lengths.sum())
        val edge = 0.004f * SAMPLE_RATE
        var o = 0
        notes.forEachIndexed { n, note ->
            val len = lengths[n]
            for (i in 0 until len) {
                val t = i.toFloat() / SAMPLE_RATE
                val attack = minOf(1f, i / edge)
                val release = minOf(1f, (len - 1 - i) / edge)
                val decay = exp(-3f * t / note.seconds)
                val s = sin(2.0 * PI * note.hz * t).toFloat() * attack * release * decay * volume
                out[o++] = (s * Short.MAX_VALUE).toInt().toShort()
            }
        }
        return out
    }
}

/** The guided first minute, then one small experiment for the viewer to run themselves. */
data class GuideProgress(
    val changedDigits: Boolean = false,
    val openedModel: Boolean = false,
    val removedHead: Boolean = false,
    val openedEvidence: Boolean = false,
    val foundSpareHead: Boolean = false,
) {
    val step: GuideStep
        get() = when {
            !changedDigits -> GuideStep.CHANGE_DIGITS
            !openedModel -> GuideStep.OPEN_MODEL
            !removedHead -> GuideStep.REMOVE_HEAD
            !openedEvidence -> GuideStep.OPEN_EVIDENCE
            !foundSpareHead -> GuideStep.CHALLENGE
            else -> GuideStep.DONE
        }

    fun after(action: LabAction, result: LabState): GuideProgress = when (action) {
        is LabAction.Shuffle, is LabAction.SetDigit -> copy(changedDigits = true)
        is LabAction.ToggleHead -> if (result.mask.isFull) this else copy(removedHead = true)
        else -> this
    }

    /**
     * The challenge: find a head the model barely needs. It is met by an on-device test with exactly
     * one head removed in which at least [SPARE_SHARE] of the inputs still came out sorted.
     */
    fun afterSpotCheck(mask: HeadMask, inputs: Int, sorted: Int): GuideProgress {
        val oneRemoved = mask.activeCount == Config.N_LAYERS * Config.N_HEADS - 1
        return if (oneRemoved && inputs > 0 && sorted >= SPARE_SHARE * inputs) copy(foundSpareHead = true) else this
    }

    companion object { const val SPARE_SHARE = 0.9f }
}

enum class GuideStep { CHANGE_DIGITS, OPEN_MODEL, REMOVE_HEAD, OPEN_EVIDENCE, CHALLENGE, DONE }

/** Which interface sound an action deserves. Decided here, from the states alone, so it can be tested. */
enum class Cue { TAP, REMOVE, RESTORE, WRONG, REMOVE_THEN_WRONG }

object Cues {
    fun forAction(action: LabAction, before: LabState, after: LabState): Cue = when (action) {
        is LabAction.ToggleHead -> when {
            after.mask[action.layer, action.head] -> Cue.RESTORE
            before.run.allCorrect && !after.run.allCorrect -> Cue.REMOVE_THEN_WRONG
            else -> Cue.REMOVE
        }
        LabAction.RestoreHeads -> Cue.RESTORE
        is LabAction.Shuffle, is LabAction.SetDigit -> if (after.run.allCorrect) Cue.TAP else Cue.WRONG
        is LabAction.Focus -> Cue.TAP
    }
}
