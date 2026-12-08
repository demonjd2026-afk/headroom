package dev.headroom.app.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.pico.spatial.ui.design.Text
import org.json.JSONObject

/** The numbers below are read from evals/results.json, the file the eval script wrote. */
private class Evidence(
    val inputs: Int, val correct: Int, val heads: List<Triple<Int, Int, Double>>,
    val compAttention: Double, val compRandom: Double, val suffAttention: Double, val suffRandom: Double,
)

private fun loadEvidence(json: String): Evidence {
    val r = JSONObject(json)
    val e1 = r.getJSONObject("E1_exhaustive")
    val hs = r.getJSONObject("E4_single_head_ablation").getJSONArray("heads")
    val e6 = r.getJSONObject("E6_attention_faithfulness")
    val att = e6.getJSONObject("all_layers_mean_attention")
    val rnd = e6.getJSONObject("random")
    return Evidence(
        inputs = e1.getInt("inputs"), correct = e1.getInt("sequences_correct"),
        heads = List(hs.length()) { hs.getJSONObject(it).let { h -> Triple(h.getInt("layer"), h.getInt("head"), h.getDouble("sequence_accuracy")) } },
        compAttention = att.getDouble("aopc_comprehensiveness"), compRandom = rnd.getDouble("aopc_comprehensiveness"),
        suffAttention = att.getDouble("aopc_sufficiency"), suffRandom = rnd.getDouble("aopc_sufficiency"),
    )
}

private fun pct(v: Double) = "%.1f%%".format(v * 100)
private fun points(v: Double) = "%.0f points".format(v * 100)

@Composable
fun EvidenceWindow(modifier: Modifier = Modifier) {
    val context = LocalContext.current
    val evidence = remember {
        runCatching { loadEvidence(context.assets.open("results.json").bufferedReader().use { it.readText() }) }.getOrNull()
    }
    Column(modifier.darkSheet().padding(28.dp), verticalArrangement = Arrangement.spacedBy(14.dp)) {
        Text("Evidence", fontSize = 32.sp, fontWeight = FontWeight(700), color = Palette.ink)
        if (evidence == null) {
            Text("The measurements file could not be read.", fontSize = 16.sp, color = Palette.wrong)
        } else {
            Card(Modifier.fillMaxWidth()) {
                Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    Text("Checked on every possible input", fontSize = 18.sp, fontWeight = FontWeight(700), color = Palette.ink)
                    Text(
                        "There are %,d ways to pick six digits. The intact model sorted %,d of them.".format(evidence.inputs, evidence.correct),
                        fontSize = 15.sp, color = Palette.dim,
                    )
                }
            }
            Card(Modifier.fillMaxWidth()) {
                Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    Text("Remove one head: how often it still sorts", fontSize = 18.sp, fontWeight = FontWeight(700), color = Palette.ink)
                    for ((l, h, acc) in evidence.heads) {
                        Text("Layer ${l + 1} head ${h + 1}: ${pct(acc)}", fontSize = 15.sp, color = Palette.heads[h])
                    }
                    Text("Measured on 100,000 inputs.", fontSize = 13.sp, color = Palette.dim)
                }
            }
            Card(Modifier.fillMaxWidth()) {
                Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    Text("How far to trust the beams", fontSize = 18.sp, fontWeight = FontWeight(700), color = Palette.ink)
                    Text(
                        "Confidence runs from 0 to 100. Hiding the positions the heads look at most lowers it by ${points(evidence.compAttention)} on average. " +
                            "Hiding random positions lowers it by ${points(evidence.compRandom)}.",
                        fontSize = 15.sp, color = Palette.dim,
                    )
                    Text(
                        "Showing only those positions still costs ${points(evidence.suffAttention)} (random: ${points(evidence.suffRandom)}). " +
                            "So the beams are informative, and they are not the whole story.",
                        fontSize = 15.sp, color = Palette.dim,
                    )
                }
            }
        }
    }
}
