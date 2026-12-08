package dev.headroom.app

import android.util.Log
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import dev.headroom.core.GuideProgress
import dev.headroom.core.Lab
import dev.headroom.core.LabAction
import dev.headroom.core.LabState
import dev.headroom.core.Sorter
import dev.headroom.core.Transformer
import dev.headroom.core.Weights

/**
 * The single source of truth shared by all three containers (they live in one process).
 * Every value on screen is read from [state], which is always the result of a real model run.
 */
object LabStore {
    private const val TAG = "Headroom"
    private var lab: Lab? = null

    var state: LabState? by mutableStateOf(null)
        private set

    /** Non-null when the bundled weights failed their integrity check; the UI shows this instead. */
    var error: String? by mutableStateOf(null)
        private set

    /** Where the viewer is in the guided first minute. */
    var guide: GuideProgress by mutableStateOf(GuideProgress())
        private set

    init {
        try {
            val l = Lab(Sorter(Transformer(Weights.loadBundled())))
            lab = l
            state = l.initial()
        } catch (e: Exception) {
            Log.e(TAG, "model failed to load", e)
            error = "The bundled model failed its integrity check and was not loaded."
        }
    }

    fun dispatch(action: LabAction) {
        val l = lab ?: return
        val before = state ?: return
        val after = l.reduce(before, action)
        if (after === before) return
        state = after
        guide = guide.after(action, after)
        Sfx.play(soundFor(action, before, after))
    }

    fun markModelOpened() { guide = guide.copy(openedModel = true) }
    fun markEvidenceOpened() { guide = guide.copy(openedEvidence = true) }

    private fun soundFor(action: LabAction, before: LabState, after: LabState): Sound = when (action) {
        is LabAction.ToggleHead -> when {
            after.mask[action.layer, action.head] -> Sound.RESTORE
            before.run.allCorrect && !after.run.allCorrect -> Sound.REMOVE_THEN_WRONG
            else -> Sound.REMOVE
        }
        LabAction.RestoreHeads -> Sound.RESTORE
        is LabAction.Shuffle, is LabAction.SetDigit -> if (after.run.allCorrect) Sound.TAP else Sound.WRONG
        is LabAction.Focus -> Sound.TAP
    }
}
