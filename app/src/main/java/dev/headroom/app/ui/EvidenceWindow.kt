package dev.headroom.app.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.pico.spatial.ui.design.Text
import com.pico.spatial.ui.foundation.hover.spatialHoverEffect
import dev.headroom.app.LabStore
import dev.headroom.app.Page
import dev.headroom.app.SpotCheck
import dev.headroom.core.Config
import dev.headroom.core.GuideProgress
import dev.headroom.core.HeadMask
import dev.headroom.core.LabAction
import dev.headroom.core.LabState
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.Locale
import org.json.JSONObject

private const val SPOT_CHECK_INPUTS = LabStore.SPOT_CHECK_INPUTS

/** The numbers below are read from evals/results.json, the file the eval script wrote. */
private class Evidence(
    val inputs: Int, val correct: Int, val ablationSample: Int,
    val headAccuracy: List<Double>, // [layer * 4 + head], share of inputs still sorted with that head removed
    val hideAttended: Double, val hideRandom: Double, val keepAttended: Double, val keepRandom: Double,
    val subsetSample: Int, val subsetAccuracy: List<Double>, // [HeadMask.code], all 256 ways to remove heads
)

private var cachedEvidence: Evidence? = null

private fun loadEvidence(json: String): Evidence {
    val r = JSONObject(json)
    val e1 = r.getJSONObject("E1_exhaustive")
    val e4 = r.getJSONObject("E4_single_head_ablation")
    val hs = e4.getJSONArray("heads")
    val acc = DoubleArray(Config.N_LAYERS * Config.N_HEADS)
    for (i in 0 until hs.length()) {
        val h = hs.getJSONObject(i)
        acc[h.getInt("layer") * Config.N_HEADS + h.getInt("head")] = h.getDouble("sequence_accuracy")
    }
    val e6 = r.getJSONObject("E6_attention_faithfulness")
    val att = e6.getJSONObject("all_layers_mean_attention")
    val rnd = e6.getJSONObject("random")
    val e7 = r.getJSONObject("E7_all_head_subsets")
    val subsets = e7.getJSONArray("accuracy_by_mask_bits")
    return Evidence(
        subsetSample = e7.getInt("n"), subsetAccuracy = List(subsets.length()) { subsets.getDouble(it) },
        inputs = e1.getInt("inputs"), correct = e1.getInt("sequences_correct"), ablationSample = e4.getInt("sample"),
        headAccuracy = acc.toList(),
        hideAttended = att.getDouble("aopc_comprehensiveness"), hideRandom = rnd.getDouble("aopc_comprehensiveness"),
        keepAttended = att.getDouble("aopc_sufficiency"), keepRandom = rnd.getDouble("aopc_sufficiency"),
    )
}

private fun pct(v: Double) = String.format(Locale.US, "%.1f%%", v * 100)
private fun points(v: Double) = String.format(Locale.US, "%.0f", v * 100)
private fun count(n: Int) = String.format(Locale.US, "%,d", n)

/**
 * The evidence page of the console. Each claim can be checked three ways: read the measured number,
 * see it as a bar, or press a button and have this device re-run the experiment on fresh random inputs.
 */
@Composable
internal fun EvidencePage(state: LabState) {
    val context = LocalContext.current
    // Read the measurements once per launch; they cannot change while the app is running.
    val evidence = remember {
        cachedEvidence ?: runCatching { loadEvidence(context.assets.open("results.json").bufferedReader().use { it.readText() }) }
            .getOrNull()?.also { cachedEvidence = it }
    }
    val mask = state.mask
    Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(16.dp)) {
            PillButton("Back to the lab", "return to the lab page", Palette.guide, Palette.dark) { LabStore.show(Page.LAB) }
            val verdict = if (state.run.allCorrect) "sorting correctly" else "getting ${state.run.correctCount} of ${Config.N_DIGITS} right"
            Text(
                "Evidence. Right now ${mask.activeCount} of ${Config.N_LAYERS * Config.N_HEADS} heads are running and the model is $verdict.",
                fontSize = 16.sp, color = Palette.dim,
            )
        }
        if (evidence == null) {
            Text("The measurements file could not be read.", fontSize = 16.sp, color = Palette.wrong)
        } else {
            Row(horizontalArrangement = Arrangement.spacedBy(20.dp)) {
                Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                    Headline(evidence)
                    HeadBars(evidence, mask)
                }
                Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                    SpotCheck(evidence, mask)
                    BeamTrust(evidence)
                }
            }
        }
    }
}

@Composable
private fun Headline(e: Evidence) {
    Card(Modifier.fillMaxWidth()) {
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(20.dp)) {
            Text(count(e.correct), fontSize = 40.sp, fontWeight = FontWeight(800), color = Palette.correct)
            Column {
                Text("of ${count(e.inputs)} possible inputs sorted correctly", fontSize = 18.sp, fontWeight = FontWeight(700), color = Palette.ink)
                Text("Every way to pick six digits was tried. Nothing was sampled.", fontSize = 14.sp, color = Palette.dim)
            }
        }
    }
}

/** One bar per head: how much of the model's ability survives without it. Tap a bar to try it live. */
@Composable
private fun HeadBars(e: Evidence, mask: HeadMask) {
    Card(Modifier.fillMaxWidth()) {
        Column(verticalArrangement = Arrangement.spacedBy(5.dp)) {
            Text("Remove one head. How often does it still sort?", fontSize = 18.sp, fontWeight = FontWeight(700), color = Palette.ink)
            Text("A short bar means the model depends on that head. Tap a bar to remove that head now.", fontSize = 14.sp, color = Palette.dim)
            for (l in 0 until Config.N_LAYERS) for (h in 0 until Config.N_HEADS) {
                val value = e.headAccuracy[l * Config.N_HEADS + h]
                val removed = !mask[l, h]
                Row(
                    Modifier.fillMaxWidth()
                        .clip(RoundedCornerShape(8.dp))
                        .background(if (removed) Palette.panel else Color.Transparent)
                        .spatialHoverEffect()
                        .clickable { LabStore.dispatch(LabAction.ToggleHead(l, h)) }
                        .semantics { contentDescription = "toggle layer ${l + 1} head ${h + 1}" }
                        .padding(horizontal = 6.dp, vertical = 3.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    Text("L${l + 1} head ${h + 1}", modifier = Modifier.width(86.dp), fontSize = 15.sp, fontWeight = FontWeight(600), color = Palette.head(l, h))
                    Bar(value.toFloat(), Palette.head(l, h), Modifier.weight(1f))
                    Text(pct(value), modifier = Modifier.width(62.dp), fontSize = 15.sp, fontWeight = FontWeight(700), color = Palette.ink)
                    Text(if (removed) "removed" else "", modifier = Modifier.width(70.dp), fontSize = 13.sp, color = Palette.guide)
                }
            }
            Text("Measured on ${count(e.ablationSample)} inputs, one head removed at a time.", fontSize = 13.sp, color = Palette.dim)
        }
    }
}

/** Re-runs the experiment on this device, with whichever heads are removed right now. */
@Composable
private fun SpotCheck(e: Evidence, mask: HeadMask) {
    val scope = rememberCoroutineScope()
    var running by remember { mutableStateOf(false) }
    // A result only ever describes the heads it was measured with.
    val sorted = LabStore.spotCheck?.takeIf { it.mask == mask && it.inputs == SPOT_CHECK_INPUTS }?.sorted

    val removed = (0 until Config.N_LAYERS).flatMap { l -> (0 until Config.N_HEADS).filter { !mask[l, it] }.map { l to it } }
    val expected: String? = when (removed.size) {
        0 -> "Measured offline on all ${count(e.inputs)} inputs: ${pct(e.correct.toDouble() / e.inputs)}"
        1 -> removed[0].let { (l, h) -> "Measured offline on ${count(e.ablationSample)} inputs: ${pct(e.headAccuracy[l * Config.N_HEADS + h])}" }
        // every combination of removed heads was measured too (evals E7), so there is always a number to compare with
        else -> e.subsetAccuracy.getOrNull(mask.code)?.let { "Measured offline on ${count(e.subsetSample)} inputs with these ${removed.size} heads out: ${pct(it)}" }
    }
    Card(Modifier.fillMaxWidth()) {
        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text("Do not take our word for it", fontSize = 18.sp, fontWeight = FontWeight(700), color = Palette.ink)
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(16.dp)) {
                PillButton(
                    text = if (running) "Running" else "Test $SPOT_CHECK_INPUTS random inputs now",
                    description = "run a spot check on this device",
                    container = Palette.guide, content = Palette.dark,
                ) {
                    if (!running) {
                        running = true
                        scope.launch {
                            val measuredWith = mask
                            val result = withContext(Dispatchers.Default) { LabStore.measure(measuredWith, SPOT_CHECK_INPUTS) }
                            if (result != null) LabStore.recordSpotCheck(SpotCheck(measuredWith, SPOT_CHECK_INPUTS, result))
                            running = false
                        }
                    }
                }
                Text("${mask.activeCount} of ${Config.N_LAYERS * Config.N_HEADS} heads running", fontSize = 15.sp, color = Palette.dim)
            }
            val s = sorted
            if (s != null) {
                val share = s.toDouble() / SPOT_CHECK_INPUTS
                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    // Green when the model still sorts nine in ten, the same line the challenge uses.
                    Bar(share.toFloat(), if (share >= GuideProgress.SPARE_SHARE) Palette.correct else Palette.wrong, Modifier.weight(1f))
                    Text("$s of $SPOT_CHECK_INPUTS sorted, ${pct(share)}", fontSize = 16.sp, fontWeight = FontWeight(700), color = Palette.ink)
                }
                Text("Run just now on this device, on inputs chosen at random.", fontSize = 13.sp, color = Palette.dim)
            }
            Text(
                expected ?: "No offline measurement is available for this combination.",
                fontSize = 14.sp, color = Palette.dim,
            )
        }
    }
}

@Composable
private fun BeamTrust(e: Evidence) {
    Card(Modifier.fillMaxWidth()) {
        Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
            Text("How far to trust the beams", fontSize = 18.sp, fontWeight = FontWeight(700), color = Palette.ink)
            Text("Confidence lost, out of 100, when positions are hidden from the intact model:", fontSize = 14.sp, color = Palette.dim)
            Compare("the positions the heads look at most", e.hideAttended, Palette.head(0, 0))
            Compare("the same number of random positions", e.hideRandom, Palette.off)
            Text(
                String.format(Locale.US, "Averaged over all heads, hiding what they look at hurts %.1f times as much as hiding random positions, so where the heads look is informative. ", e.hideAttended / e.hideRandom) +
                    "Showing only those positions still loses ${points(e.keepAttended)} points, so it is not the whole story.",
                fontSize = 14.sp, color = Palette.dim,
            )
        }
    }
}

@Composable
private fun Compare(label: String, value: Double, color: Color) {
    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
        Text(label, modifier = Modifier.width(230.dp), fontSize = 14.sp, color = Palette.ink)
        Bar(value.toFloat(), color, Modifier.weight(1f))
        Text(points(value), modifier = Modifier.width(36.dp), fontSize = 15.sp, fontWeight = FontWeight(700), color = Palette.ink)
    }
}

/** A horizontal bar whose filled share is exactly [fraction]; nothing is rounded up to look better. */
@Composable
private fun Bar(fraction: Float, color: Color, modifier: Modifier = Modifier) {
    Box(modifier.height(16.dp).clip(RoundedCornerShape(8.dp)).background(Palette.panel)) {
        Box(Modifier.fillMaxWidth(fraction.coerceIn(0f, 1f)).fillMaxHeight().clip(RoundedCornerShape(8.dp)).background(color))
    }
}
