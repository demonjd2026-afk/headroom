package dev.headroom.core

/**
 * What each head is worth. For each head: how many inputs in a hundred the model stops sorting when
 * that one head is removed and the other seven stay in.
 *
 * These are offline measurements on 100,000 inputs (evals E4), copied here so the 3D view can show
 * them on the heads without reading a file. A test fails if they ever differ from evals/results.json.
 */
object HeadCosts {
    private val LOST = intArrayOf(69, 33, 58, 94, 6, 6, 0, 44)

    const val SAMPLE = 100_000

    /** Points of accuracy lost, out of 100, when head ([layer], [head]) alone is removed. */
    fun lost(layer: Int, head: Int): Int {
        require(layer in 0 until Config.N_LAYERS && head in 0 until Config.N_HEADS) { "no such head" }
        return LOST[layer * Config.N_HEADS + head]
    }
}
