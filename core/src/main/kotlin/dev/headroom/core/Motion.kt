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

/** The guided first minute, then two experiments for the viewer to run themselves. */
data class GuideProgress(
    val changedDigits: Boolean = false,
    val openedModel: Boolean = false,
    val removedHead: Boolean = false,
    val openedEvidence: Boolean = false,
    /** An on-device test showed a head the model can spare: one head out and [SPARE_SHARE] sorted, or a working pair. */
    val sparedOne: Boolean = false,
    /** An on-device test with exactly two heads out still sorted [PAIR_SHARE] of its inputs. */
    val sparedTwo: Boolean = false,
) {
    val step: GuideStep
        get() = when {
            !changedDigits -> GuideStep.CHANGE_DIGITS
            !openedModel -> GuideStep.OPEN_MODEL
            !removedHead -> GuideStep.REMOVE_HEAD
            !openedEvidence -> GuideStep.OPEN_EVIDENCE
            !sparedOne -> GuideStep.CHALLENGE
            !sparedTwo -> GuideStep.LIMIT
            else -> GuideStep.DONE
        }

    fun after(action: LabAction, result: LabState): GuideProgress = when (action) {
        is LabAction.Shuffle, is LabAction.SetDigit -> copy(changedDigits = true)
        // Taking a head out is already experimenting, so it also counts as having started.
        is LabAction.ToggleHead -> if (result.mask.isFull) this else copy(changedDigits = true, removedHead = true)
        else -> this
    }

    /** Records an on-device test. Running one is itself looking at evidence. */
    fun afterSpotCheck(mask: HeadMask, inputs: Int, sorted: Int): GuideProgress {
        val out = Config.N_LAYERS * Config.N_HEADS - mask.activeCount
        val share = if (inputs > 0) sorted.toFloat() / inputs else 0f
        return copy(
            openedEvidence = true,
            // Someone who goes straight to a working pair has also found a spare head.
            sparedOne = sparedOne || (out == 1 && share >= SPARE_SHARE) || (out == 2 && share >= PAIR_SHARE),
            sparedTwo = sparedTwo || (out == 2 && share >= PAIR_SHARE),
        )
    }

    /**
     * The thresholds are set from measurement, not taste. Every one of the 256 ways to remove heads was
     * run offline (evals E7): three single heads keep the model above 90%; two pairs keep it at 89% and 88%
     * and every other pair is below 70%; no three heads can be removed without falling below 60%.
     * A test checks these statements against the results file.
     */
    companion object {
        const val SPARE_SHARE = 0.9f
        const val PAIR_SHARE = 0.8f
        /** Offline accuracy, in percent, of the best way to remove two heads and of the best way to remove three (E7). */
        const val BEST_PAIR_PERCENT = 89
        const val BEST_TRIPLE_PERCENT = 57
    }
}

enum class GuideStep { CHANGE_DIGITS, OPEN_MODEL, REMOVE_HEAD, OPEN_EVIDENCE, CHALLENGE, LIMIT, DONE }

/** Where the viewer is looking. The same step is worded for what can actually be done there. */
enum class Place { LAB, MODEL, EVIDENCE, VOLUME }

/** The one instruction shown at a time. Kept here, away from the UI, so every case can be tested. */
object GuideText {
    /**
     * [tested] is the share still sorted in the last on-device test of the heads that are in right now,
     * or null if they have not been tested. It lets the challenge say why an attempt did not pass.
     */
    fun line(progress: GuideProgress, place: Place, state: LabState, tested: Float? = null): String {
        val wrong = state.run.slots.filter { !it.correct }
        val sure = if (wrong.isEmpty()) 0 else Percent.of(wrong.maxOf { it.confidence })
        val intact = state.mask.isFull
        val out = Config.N_LAYERS * Config.N_HEADS - state.mask.activeCount
        val step = progress.step
        // A challenge attempt that did not pass: say what the test showed and what to do next.
        if (tested != null && (step == GuideStep.CHALLENGE || step == GuideStep.LIMIT)) {
            val share = Percent.of(tested)
            if (step == GuideStep.CHALLENGE && out == 1 && tested < GuideProgress.SPARE_SHARE)
                return "Only $share% still sorted, so the model needs that head. Put it back and try a different one."
            if (step == GuideStep.CHALLENGE && out != 1)
                return "That test had ${heads(out)} out. For this step leave exactly one out, then test again."
            if (step == GuideStep.LIMIT && out == 2 && tested < GuideProgress.PAIR_SHARE)
                return "Only $share% still sorted with that pair. Put one back and try a different second head. Aim for 80%."
        }
        // The same page is opened by a button called "Evidence" on the lab page and "Open the evidence" on the model page.
        val evidence = if (place == Place.LAB) "Evidence" else "Open the evidence"
        val early = step == GuideStep.CHANGE_DIGITS || step == GuideStep.OPEN_MODEL || step == GuideStep.REMOVE_HEAD
        return when (place) {
            Place.EVIDENCE -> when {
                early -> "Tap a bar to take that head out, then press Test 500 to check the number on this device."
                step == GuideStep.OPEN_EVIDENCE -> "Press Test 500: the device re-runs the experiment on fresh inputs."
                step == GuideStep.CHALLENGE -> "Your turn: find a head the model barely needs. Leave one head out (tap its bar), then press Test 500. Aim for 90% or more."
                step == GuideStep.LIMIT -> limit(progress, out)
                else -> done()
            }
            Place.VOLUME -> when (step) {
                // Opening the volume is itself the "open the model" step, so both early steps read the same here.
                GuideStep.CHANGE_DIGITS, GuideStep.OPEN_MODEL -> "Start here: tap Shuffle to give the model six new digits."
                GuideStep.REMOVE_HEAD -> "Now break it: pull L1 head 4, the blue one, out of the model. Or just tap it."
                GuideStep.OPEN_EVIDENCE ->
                    if (intact) "All heads are back in. Take one out again, or tap Test 500."
                    else if (wrong.isEmpty()) "This input survived. Tap Shuffle to find one that breaks, or tap Test 500."
                    else "It is $sure% sure, and it is wrong. Tap Test 500 to see how often that happens."
                GuideStep.CHALLENGE -> "Your turn: find a head the model barely needs. Leave one head out and tap Test 500. Aim for 90% or more."
                GuideStep.LIMIT -> limit(progress, out)
                GuideStep.DONE -> done()
            }
            Place.LAB, Place.MODEL -> when (if (step == GuideStep.CHANGE_DIGITS && place == Place.MODEL) GuideStep.REMOVE_HEAD else step) {
                GuideStep.CHANGE_DIGITS -> "Start here: press Shuffle to give the model six new digits."
                GuideStep.OPEN_MODEL -> (if (state.run.allCorrect) "It sorted them. " else "") + "Press See how it works, or Step inside it in 3D."
                GuideStep.REMOVE_HEAD -> "Now break it: remove Layer 1 head 4, the blue one."
                GuideStep.OPEN_EVIDENCE ->
                    if (intact) "All heads are back in. Take one out again, or press $evidence."
                    else if (wrong.isEmpty()) "This input survived. Shuffle to find one that breaks, or press $evidence."
                    else "It is $sure% sure, and it is wrong. Press $evidence to see how much each head matters."
                GuideStep.CHALLENGE -> "Your turn: find a head the model barely needs. Press $evidence, leave one head out and test it."
                GuideStep.LIMIT -> limit(progress, out)
                GuideStep.DONE -> done()
            }
        }
    }

    private fun limit(progress: GuideProgress, out: Int): String =
        "You found a spare head. Now find two it can lose together: leave two out and test. Aim for 80%. " +
            "Only two pairs manage it. Right now ${heads(out)} out."

    private fun done(): String =
        "That is its headroom: one head costs almost nothing, the best pair keeps ${GuideProgress.BEST_PAIR_PERCENT}%, and no three can go " +
            "(best: ${GuideProgress.BEST_TRIPLE_PERCENT}%). All 256 ways were measured."

    private fun heads(n: Int) = if (n == 1) "1 head" else "$n heads"
}

/** One way to turn a share into a whole percentage, used everywhere a confidence or accuracy is shown. */
object Percent {
    /** Rounded, except that anything short of certain is never shown as 100 and anything above zero never as 0. */
    fun of(share: Float): Int {
        val v = share.coerceIn(0f, 1f)
        return when {
            v >= 1f -> 100
            v <= 0f -> 0
            else -> Math.round(v * 100).coerceIn(1, 99)
        }
    }
}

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
