package dev.headroom.core

import kotlin.random.Random

/** Everything the UI shows, derived from one real model run. Immutable. */
data class LabState(val digits: List<Int>, val mask: HeadMask, val focusSlot: Int, val run: SortRun, val influence: Influence)

sealed interface LabAction {
    data class SetDigit(val index: Int, val value: Int) : LabAction
    data class Shuffle(val seed: Long) : LabAction
    data class ToggleHead(val layer: Int, val head: Int) : LabAction
    data class Focus(val slot: Int) : LabAction
    data object RestoreHeads : LabAction
}

/** Pure state transitions. Invalid actions leave the state unchanged instead of throwing. */
class Lab(private val sorter: Sorter) {
    fun initial(): LabState = build(listOf(7, 2, 9, 2, 0, 5), HeadMask.ALL, 0)

    fun reduce(s: LabState, a: LabAction): LabState = when (a) {
        is LabAction.SetDigit ->
            if (a.index in 0 until Config.N_DIGITS && a.value in 0..9)
                build(s.digits.toMutableList().also { it[a.index] = a.value }, s.mask, s.focusSlot) else s
        is LabAction.Shuffle -> Random(a.seed).let { r ->
            // Draw until the digits actually change, so a shuffle is never a visible no-op.
            var digits: List<Int>
            do { digits = List(Config.N_DIGITS) { r.nextInt(10) } } while (digits == s.digits)
            build(digits, s.mask, s.focusSlot)
        }
        is LabAction.ToggleHead ->
            if (a.layer in 0 until Config.N_LAYERS && a.head in 0 until Config.N_HEADS)
                build(s.digits, s.mask.toggled(a.layer, a.head), s.focusSlot) else s
        is LabAction.Focus -> if (a.slot in 0 until Config.N_DIGITS && a.slot != s.focusSlot) s.copy(focusSlot = a.slot) else s
        LabAction.RestoreHeads -> if (s.mask.isFull) s else build(s.digits, HeadMask.ALL, s.focusSlot)
    }

    private fun build(digits: List<Int>, mask: HeadMask, focus: Int): LabState {
        val run = sorter.run(digits.toIntArray(), mask)
        return LabState(digits, mask, focus, run, sorter.influence(run))
    }
}
