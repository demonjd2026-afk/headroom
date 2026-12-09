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
     * Sorts [n] fresh random inputs with [mask] applied and returns how many came out fully sorted.
     * This is the on-device spot check behind the Evidence window's "run it yourself" button.
     */
    fun countSorted(mask: HeadMask, n: Int, seed: Long): Int {
        require(n in 1..100_000) { "n out of range: $n" }
        val random = kotlin.random.Random(seed)
        var sorted = 0
        repeat(n) { if (run(IntArray(Config.N_DIGITS) { random.nextInt(10) }, mask).allCorrect) sorted++ }
        return sorted
    }
}

/** What one head is doing while the model writes one answer. Every field is read from the trace. */
data class HeadFact(
    val layer: Int, val head: Int,
    /** The position this head attends to most. */
    val source: Int,
    /** Share of the head's attention on [source], 0..1. */
    val share: Float,
    /** Size of what the head wrote, relative to the strongest head, 0..1. */
    val strength: Float,
)

object Narration {
    /** The running heads that write the most while the model produces answer [slot], strongest first. */
    fun strongestHeads(run: SortRun, slot: Int, limit: Int): List<HeadFact> {
        require(limit >= 0) { "limit must not be negative" }
        val query = run.queryPosition(slot)
        var max = 1e-6f
        for (l in 0 until Config.N_LAYERS) for (h in 0 until Config.N_HEADS) max = maxOf(max, run.trace.headOutputNorm(l, h, query))
        val facts = ArrayList<HeadFact>()
        for (l in 0 until Config.N_LAYERS) for (h in 0 until Config.N_HEADS) {
            if (!run.mask[l, h]) continue
            var best = 0
            for (p in 1..query) if (run.trace.attention(l, h, query, p) > run.trace.attention(l, h, query, best)) best = p
            facts += HeadFact(l, h, best, run.trace.attention(l, h, query, best), run.trace.headOutputNorm(l, h, query) / max)
        }
        return facts.sortedByDescending { it.strength }.take(limit)
    }
}
