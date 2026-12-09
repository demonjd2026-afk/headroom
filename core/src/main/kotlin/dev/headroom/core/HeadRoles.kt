package dev.headroom.core

/**
 * Which head finds which answer. For each head and each answer slot: on how many inputs in a hundred
 * the position the head looks at most is the input digit the model is about to write.
 *
 * These are offline measurements on 20,000 inputs with the intact model (evals E8), copied here so the
 * 3D view can show them without reading a file. A test fails if they ever differ from evals/results.json.
 */
object HeadRoles {
    private val FINDS = arrayOf(
        intArrayOf(82, 44, 24, 35, 0, 0), // layer 1 head 1
        intArrayOf(27, 8, 14, 29, 43, 54), // layer 1 head 2
        intArrayOf(51, 35, 36, 15, 34, 0), // layer 1 head 3
        intArrayOf(0, 0, 25, 33, 36, 100), // layer 1 head 4
        intArrayOf(49, 27, 9, 3, 6, 14), // layer 2 head 1
        intArrayOf(14, 21, 10, 7, 8, 7), // layer 2 head 2
        intArrayOf(35, 56, 55, 46, 31, 9), // layer 2 head 3
        intArrayOf(1, 7, 23, 41, 38, 18), // layer 2 head 4
    )

    /** What a head would score by looking at a random input digit, per answer slot. */
    private val CHANCE = intArrayOf(22, 26, 27, 27, 26, 22)

    const val SAMPLE = 20_000

    fun finds(layer: Int, head: Int, slot: Int): Int {
        require(layer in 0 until Config.N_LAYERS && head in 0 until Config.N_HEADS && slot in 0 until Config.N_DIGITS) { "out of range" }
        return FINDS[layer * Config.N_HEADS + head][slot]
    }

    fun chance(slot: Int): Int {
        require(slot in 0 until Config.N_DIGITS) { "slot out of range" }
        return CHANCE[slot]
    }

    /** The head that finds answer [slot] most often, as (layer, head). */
    fun best(slot: Int): Pair<Int, Int> {
        var top = 0
        for (i in FINDS.indices) if (FINDS[i][slot] > FINDS[top][slot]) top = i
        return (top / Config.N_HEADS) to (top % Config.N_HEADS)
    }
}
