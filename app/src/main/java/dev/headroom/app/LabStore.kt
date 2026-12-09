package dev.headroom.app

import android.os.Handler
import android.os.Looper
import android.util.Log
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import dev.headroom.core.Cues
import dev.headroom.core.GuideProgress
import dev.headroom.core.HeadMask
import dev.headroom.core.Lab
import dev.headroom.core.LabAction
import dev.headroom.core.LabState
import dev.headroom.core.Place
import dev.headroom.core.Sorter
import dev.headroom.core.Transformer
import dev.headroom.core.Weights
import kotlin.concurrent.thread

/**
 * The single source of truth shared by the console window and the 3D volume (they live in one process).
 * Every value on screen is read from [state], which is always the result of a real model run.
 */
object LabStore {
    private const val TAG = "Headroom"
    private var lab: Lab? = null
    private var sorter: Sorter? = null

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
            val srt = Sorter(Transformer(Weights.loadBundled()))
            val l = Lab(srt)
            sorter = srt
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
        Sfx.play(Sound.of(Cues.forAction(action, before, after)))
    }

    /** The last on-device spot check and the heads it was measured with. Kept here so it survives page changes. */
    var spotCheck: SpotCheck? by mutableStateOf(null)
        private set

    /** Runs the bundled model on [n] fresh random inputs. Pure computation; call it off the main thread. */
    fun measure(mask: HeadMask, n: Int): Int? = sorter?.countSorted(mask, n, System.nanoTime())

    fun recordSpotCheck(result: SpotCheck) {
        spotCheck = result
        val next = guide.afterSpotCheck(result.mask, result.inputs, result.sorted)
        if (next.step != guide.step && next.sparedOne) Sfx.play(Sound.RESTORE)
        guide = next
    }

    /** The share still sorted in the last spot check of exactly these heads, or null if they were not tested. */
    fun testedShare(mask: HeadMask): Float? = spotCheck?.takeIf { it.mask == mask && it.inputs > 0 }?.let { it.sorted.toFloat() / it.inputs }

    /** True when the last spot check could not run. The guide says so instead of showing nothing. */
    var testFailed: Boolean by mutableStateOf(false)
        private set

    /** True while a spot check is running. */
    var testing: Boolean by mutableStateOf(false)
        private set

    /** Runs a spot check with the heads that are in right now, off the main thread, and records it. */
    fun runSpotCheck() {
        val mask = state?.mask ?: return
        if (testing) return
        testing = true
        Sfx.play(Sound.TAP)
        thread(name = "headroom-spot-check") {
            val sorted = runCatching { measure(mask, SPOT_CHECK_INPUTS) }.onFailure { Log.e(TAG, "spot check failed", it) }.getOrNull()
            main.post {
                if (sorted != null) recordSpotCheck(SpotCheck(mask, SPOT_CHECK_INPUTS, sorted))
                testFailed = sorted == null // said on screen, never swallowed
                testing = false
            }
        }
    }

    const val SPOT_CHECK_INPUTS = 500
    private val main = Handler(Looper.getMainLooper())

    /** Where the viewer is looking, for wording the guide. */
    val place: Place
        get() = when {
            modelOpen -> Place.VOLUME
            page == Page.MODEL -> Place.MODEL
            page == Page.EVIDENCE -> Place.EVIDENCE
            else -> Place.LAB
        }

    /** Which page the console shows. Everything lives in one window, so nothing has to be searched for. */
    var page: Page by mutableStateOf(Page.LAB)
        private set

    fun show(target: Page) {
        page = target
        guide = when (target) {
            Page.MODEL -> guide.copy(openedModel = true)
            Page.EVIDENCE -> guide.copy(openedEvidence = true)
            Page.LAB -> guide
        }
        Sfx.play(Sound.TAP)
    }

    /** True while the optional 3D model volume is on screen. Set by the volume itself. */
    var modelOpen: Boolean by mutableStateOf(false)
        private set

    /** Closes the 3D volume. Registered by the console, which owns the window navigator. */
    var closeModel: (() -> Unit)? = null

    fun onModelShown(shown: Boolean) {
        modelOpen = shown
        if (shown) guide = guide.copy(openedModel = true)
    }

    /** Called by the Back orb inside the 3D volume and by the console's Back button. */
    fun leaveModel() {
        Sfx.play(Sound.TAP)
        runCatching { closeModel?.invoke() }
    }
}

enum class Page { LAB, MODEL, EVIDENCE }

/** [sorted] of [inputs] random inputs came out sorted with [mask] applied. */
data class SpotCheck(val mask: HeadMask, val inputs: Int, val sorted: Int)
