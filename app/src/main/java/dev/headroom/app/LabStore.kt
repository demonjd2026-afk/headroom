package dev.headroom.app

import android.util.Log
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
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
        val s = state ?: return
        state = l.reduce(s, action)
    }
}
