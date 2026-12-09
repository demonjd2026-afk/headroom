package dev.headroom.core

/** One output slot of a run: what the model wrote, how sure it was, and what was correct. */
data class SlotResult(val predicted: Int, val confidence: Float, val expected: Int) {
    val correct: Boolean get() = predicted == expected
}

/** A full greedy run: six digits in, six digits out, the model feeding on its own outputs. */
class SortRun(val digits: IntArray, val mask: HeadMask, val slots: List<SlotResult>, val trace: Trace) {
    val allCorrect: Boolean get() = slots.all { it.correct }
    val correctCount: Int get() = slots.count { it.correct }

    /** The 12 tokens the model actually saw: digits, SEP, then its own first five outputs. */
    val inputTokens: IntArray
        get() = digits + intArrayOf(Config.SEP) + IntArray(Config.N_DIGITS - 1) { slots[it].predicted }

    /** Sequence position whose prediction fills output [slot] (0-based). */
    fun queryPosition(slot: Int): Int {
        require(slot in 0 until Config.N_DIGITS) { "slot out of range: $slot" }
        return Config.N_DIGITS + slot
    }
}

class Sorter(private val model: Transformer) {
    /**
     * Runs the model autoregressively. With heads ablated the model can emit the SEP token or a wrong
     * digit; that output is fed back in unchanged, exactly as the damaged model would experience it.
     */
    fun run(digits: IntArray, mask: HeadMask = HeadMask.ALL): SortRun {
        require(digits.size == Config.N_DIGITS) { "need ${Config.N_DIGITS} digits, got ${digits.size}" }
        require(digits.all { it in 0..9 }) { "digits must be 0..9" }
        val expected = digits.sortedArray()
        val seq = IntArray(Config.SEQ)
        digits.copyInto(seq)
        seq[Config.N_DIGITS] = Config.SEP
        val slots = ArrayList<SlotResult>(Config.N_DIGITS)
        var trace: Trace? = null
        for (step in 0 until Config.N_DIGITS) {
            val pos = Config.N_DIGITS + step
            val t = model.forward(seq.copyOf(pos + 1), mask)
            val pred = t.argmax(pos)
            slots += SlotResult(pred, t.probabilities(pos)[pred], expected[step])
            if (pos + 1 < Config.SEQ) seq[pos + 1] = pred
            trace = t
        }
        // The final step saw all 12 tokens. Causal masking means its activations at earlier positions
        // are identical to the ones each earlier step computed, so one trace describes the whole run.
        return SortRun(digits.copyOf(), mask, slots, trace!!)
    }

    /**
     * Measures every running head's influence on every answer of [run]: the same twelve tokens are fed
     * through again with that one head also removed, and the confidence in each written digit is compared.
     * Eight forward passes in total.
     */
    fun influence(run: SortRun): Influence {
        val tokens = run.inputTokens
        val drops = FloatArray(Config.N_DIGITS * Influence.HEADS)
        val feeds = FloatArray(Config.N_DIGITS * Config.N_HEADS * Config.N_HEADS)
        for (l in 0 until Config.N_LAYERS) for (h in 0 until Config.N_HEADS) {
            if (!run.mask[l, h]) continue
            val without = model.forward(tokens, run.mask.toggled(l, h))
            for (slot in 0 until Config.N_DIGITS) {
                val q = run.queryPosition(slot)
                val digit = run.slots[slot].predicted
                drops[slot * Influence.HEADS + l * Config.N_HEADS + h] = run.trace.probabilities(q)[digit] - without.probabilities(q)[digit]
                // Composition: with this layer-1 head gone, how much does each layer-2 head's output change?
                if (l == 0) for (b in 0 until Config.N_HEADS) {
                    if (run.mask[1, b]) feeds[(slot * Config.N_HEADS + h) * Config.N_HEADS + b] = run.trace.headOutputChange(without, 1, b, q)
                }
            }
        }
        return Influence(drops, feeds)
    }

    /**
     * Sorts [n] fresh random inputs with [mask] applied and returns how many came out fully sorted.
     * This is the on-device spot check behind the evidence page's "Test 500 random inputs now" button.
     */
    fun countSorted(mask: HeadMask, n: Int, seed: Long): Int {
        require(n in 1..100_000) { "n out of range: $n" }
        val random = kotlin.random.Random(seed)
        var sorted = 0
        repeat(n) { if (run(IntArray(Config.N_DIGITS) { random.nextInt(10) }, mask).allCorrect) sorted++ }
        return sorted
    }
}

/**
 * How much each head matters for each answer in one run, measured by taking that head out.
 * [drop] is the fall in the model's confidence in the digit it wrote (0..1 scale; can be slightly
 * negative when removing a head happens to help). A head that is already removed has a drop of 0.
 */
class Influence(private val drops: FloatArray, private val feeds: FloatArray = FloatArray(Config.N_DIGITS * Config.N_HEADS * Config.N_HEADS)) {
    init {
        require(drops.size == Config.N_DIGITS * HEADS) { "wrong size" }
        require(feeds.size == Config.N_DIGITS * Config.N_HEADS * Config.N_HEADS) { "wrong size" }
    }

    /**
     * How much layer-1 head [from] feeds layer-2 head [to] while the model writes answer [slot]: the
     * share by which that layer-2 head's output changes when the layer-1 head is removed, capped at 1.
     * Measured on the input on screen; 0 when either head is already removed.
     */
    fun feed(slot: Int, from: Int, to: Int): Float {
        require(slot in 0 until Config.N_DIGITS && from in 0 until Config.N_HEADS && to in 0 until Config.N_HEADS) { "out of range" }
        return feeds[(slot * Config.N_HEADS + from) * Config.N_HEADS + to].coerceIn(0f, 1f)
    }

    fun drop(slot: Int, layer: Int, head: Int): Float {
        require(slot in 0 until Config.N_DIGITS && layer in 0 until Config.N_LAYERS && head in 0 until Config.N_HEADS) { "out of range" }
        return drops[slot * HEADS + layer * Config.N_HEADS + head]
    }

    /** [drop] scaled for drawing: 0..1, relative to the most influential head for that answer. */
    fun relative(slot: Int, layer: Int, head: Int): Float {
        var max = FLOOR
        for (i in 0 until HEADS) max = maxOf(max, drops[slot * HEADS + i])
        return (drop(slot, layer, head) / max).coerceIn(0f, 1f)
    }

    companion object {
        const val HEADS = Config.N_LAYERS * Config.N_HEADS
        /** Drops below this are treated as "no single head matters", so noise is not drawn as a thick line. */
        const val FLOOR = 0.05f
    }
}

/** What one head is doing while the model writes one answer. Every field is measured on the run. */
data class HeadFact(
    val layer: Int, val head: Int,
    /** The position this head attends to most. */
    val source: Int,
    /** Share of the head's attention on [source], 0..1. */
    val share: Float,
    /** The model's confidence in the digit it wrote, with every running head present. */
    val confidence: Float,
    /** The same confidence with this one head also removed. */
    val confidenceWithout: Float,
) {
    val drop: Float get() = confidence - confidenceWithout
}

object Narration {
    /** The running heads whose removal would change answer [slot] the most, most influential first. */
    fun mostInfluential(run: SortRun, influence: Influence, slot: Int, limit: Int): List<HeadFact> {
        require(limit >= 0) { "limit must not be negative" }
        val query = run.queryPosition(slot)
        val confidence = run.trace.probabilities(query)[run.slots[slot].predicted]
        val facts = ArrayList<HeadFact>()
        for (l in 0 until Config.N_LAYERS) for (h in 0 until Config.N_HEADS) {
            if (!run.mask[l, h]) continue
            var best = 0
            for (p in 1..query) if (run.trace.attention(l, h, query, p) > run.trace.attention(l, h, query, best)) best = p
            facts += HeadFact(l, h, best, run.trace.attention(l, h, query, best), confidence, confidence - influence.drop(slot, l, h))
        }
        return facts.sortedByDescending { it.drop }.take(limit)
    }
}
