package dev.headroom.app.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.pico.spatial.ui.design.Text
import com.pico.spatial.ui.foundation.hover.spatialHoverEffect
import com.pico.spatial.ui.platform.containers.LocalSpatialNavigator
import dev.headroom.app.LabStore
import dev.headroom.app.MODEL_VOLUME_ID
import dev.headroom.app.MODEL_VOLUME_TAG
import dev.headroom.app.Page
import dev.headroom.core.Config
import dev.headroom.core.HeadFact
import dev.headroom.core.Influence
import dev.headroom.core.LabAction
import dev.headroom.core.LabState
import dev.headroom.core.Narration
import dev.headroom.core.SortRun

// Diagram geometry in dp. Rows from top to bottom: what it writes, layer 2, layer 1, what it reads.
private const val GUTTER = 118f
private const val DIAGRAM_W = 800f
private const val DIAGRAM_H = 452f
private const val OUT_Y = 34f
private const val L2_Y = 150f
private const val L1_Y = 262f
private const val TOKEN_Y = 386f
private const val TOKEN_R = 20f
private const val HEAD_R = 27f
private const val OUT_R = 23f

private fun tokenX(p: Int) = GUTTER + 30f + p * ((DIAGRAM_W - GUTTER - 60f) / (Config.SEQ - 1))
private fun headX(h: Int) = GUTTER + 160f + h * 121f
private fun outX(s: Int) = GUTTER + 190f + s * 61f
private fun headY(layer: Int) = if (layer == 0) L1_Y else L2_Y

/**
 * The model, explained on one page: a labelled diagram on the left and, on the right, what it means
 * in plain words. Every line thickness and every sentence is measured on the run on screen.
 */
@Composable
internal fun ModelPage(state: LabState) {
    Row(horizontalArrangement = Arrangement.spacedBy(24.dp)) {
        Diagram(state)
        Explanation(state, Modifier.weight(1f))
    }
}

@Composable
private fun Diagram(state: LabState) {
    val run = state.run
    val query = run.queryPosition(state.focusSlot)
    val tokens = run.inputTokens

    Box(Modifier.size(DIAGRAM_W.dp, DIAGRAM_H.dp)) {
        Canvas(Modifier.size(DIAGRAM_W.dp, DIAGRAM_H.dp)) {
            fun line(x1: Float, y1: Float, x2: Float, y2: Float, weight: Float, color: Color) {
                if (weight < 0.02f) return
                drawLine(
                    color = color.copy(alpha = 0.18f + 0.82f * weight),
                    start = Offset(x1.dp.toPx(), y1.dp.toPx()), end = Offset(x2.dp.toPx(), y2.dp.toPx()),
                    strokeWidth = (1f + 9f * weight).dp.toPx(), cap = StrokeCap.Round,
                )
            }
            for (l in 0 until Config.N_LAYERS) for (h in 0 until Config.N_HEADS) {
                if (!state.mask[l, h]) continue
                for (p in 0..query) line(tokenX(p), TOKEN_Y, headX(h), headY(l), run.trace.attention(l, h, query, p), Palette.head(l, h))
                // To the answer: how much removing this head would change this answer (measured), not its attention.
                line(headX(h), headY(l), outX(state.focusSlot), OUT_Y, state.influence.relative(state.focusSlot, l, h), Palette.head(l, h))
            }
        }

        RowLabel("It writes", "tap one to inspect it", OUT_Y)
        RowLabel("Layer 2", "four attention heads", L2_Y)
        RowLabel("Layer 1", "four attention heads", L1_Y)
        RowLabel("It reads", "digits, then its answers", TOKEN_Y)

        run.slots.forEachIndexed { i, slot ->
            val tint = if (slot.correct) Palette.correct else Palette.wrong
            Node(outX(i), OUT_Y, OUT_R, tint.copy(alpha = if (i == state.focusSlot) 1f else 0.4f), tokenLabel(slot.predicted), Palette.ink, "answer ${i + 1}") {
                LabStore.dispatch(LabAction.Focus(i))
            }
        }
        for (l in 0 until Config.N_LAYERS) for (h in 0 until Config.N_HEADS) {
            val on = state.mask[l, h]
            Node(headX(h), headY(l), HEAD_R, if (on) Palette.head(l, h) else Palette.off.copy(alpha = 0.35f), if (on) "${h + 1}" else "off", if (on) Palette.dark else Palette.dim, "layer ${l + 1} head ${h + 1}") {
                LabStore.dispatch(LabAction.ToggleHead(l, h))
            }
        }
        for (p in 0 until Config.SEQ) {
            val visible = p <= query
            Node(
                tokenX(p), TOKEN_Y, TOKEN_R,
                when { !visible -> Palette.panel; p == query -> Palette.guide; else -> Palette.ink },
                if (visible) tokenLabel(tokens[p]) else "", Palette.dark, "position ${p + 1}", onClick = null,
            )
        }
        Caption("your six digits", tokenX(0) - TOKEN_R, tokenX(5) + TOKEN_R)
        Caption("separator", tokenX(6) - 40f, tokenX(6) + 40f)
        Caption("answers it has written so far", tokenX(7) - TOKEN_R, tokenX(11) + TOKEN_R)
    }
}

@Composable
private fun RowLabel(title: String, hint: String, y: Float) {
    Column(Modifier.offset(x = 0.dp, y = (y - 20f).dp).width((GUTTER - 6f).dp)) {
        Text(title, fontSize = 16.sp, fontWeight = FontWeight(700), color = Palette.ink)
        Text(hint, fontSize = 11.sp, color = Palette.dim)
    }
}

@Composable
private fun Caption(text: String, fromX: Float, toX: Float) {
    Box(Modifier.offset(x = fromX.dp, y = (TOKEN_Y + TOKEN_R + 8f).dp).width((toX - fromX).dp), contentAlignment = Alignment.Center) {
        Text(text, fontSize = 12.sp, color = Palette.dim)
    }
}

@Composable
private fun Node(x: Float, y: Float, r: Float, fill: Color, label: String, ink: Color, description: String, onClick: (() -> Unit)?) {
    var m = Modifier.offset(x = (x - r).dp, y = (y - r).dp).size((2 * r).dp).clip(CircleShape).background(fill)
        .semantics { contentDescription = description }
    if (onClick != null) m = m.spatialHoverEffect().clickable(onClick = onClick)
    Box(m, contentAlignment = Alignment.Center) {
        Text(label, fontSize = if (label.length > 1) 13.sp else 18.sp, fontWeight = FontWeight(700), color = ink)
    }
}

private fun describeSource(run: SortRun, position: Int): String {
    val token = run.inputTokens[position]
    return when {
        position < Config.N_DIGITS -> "your digit ${position + 1} (a $token)"
        position == Config.N_DIGITS -> "the separator"
        else -> "its answer ${position - Config.N_DIGITS} (a ${tokenLabel(token)})"
    }
}

private fun percent(v: Float) = "${(v.coerceIn(0f, 1f) * 100).toInt()}%"

@Composable
private fun Explanation(state: LabState, modifier: Modifier = Modifier) {
    val navigator = LocalSpatialNavigator.current
    val slot = state.run.slots[state.focusSlot]
    val facts: List<HeadFact> = Narration.mostInfluential(state.run, state.influence, state.focusSlot, 3)
    Column(modifier, verticalArrangement = Arrangement.spacedBy(10.dp)) {
        Text(
            "How it writes answer ${state.focusSlot + 1}: " + tokenLabel(slot.predicted) + if (slot.correct) "" else " (should be ${slot.expected})",
            fontSize = 20.sp, fontWeight = FontWeight(700), color = if (slot.correct) Palette.correct else Palette.wrong,
        )
        Step("1", "It reads the bottom row: your digits, a separator, and the answers it has already written.")
        Step("2", "Each coloured circle is an attention head. Lines down to the bottom row show where it looks; thicker means more attention.")
        Step("3", "Lines up to the answer are thicker for heads whose removal would change this answer more. Tap a head to remove it.")
        Card(Modifier.fillMaxWidth()) {
            Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Text("What this answer depends on", fontSize = 15.sp, fontWeight = FontWeight(700), color = Palette.ink)
                if (facts.isEmpty() || facts.first().drop < Influence.FLOOR) {
                    Text("No single head: removing any one head changes confidence in this digit by less than ${(Influence.FLOOR * 100).toInt()} points.", fontSize = 14.sp, color = Palette.ink)
                } else {
                    for (f in facts.filter { it.drop >= Influence.FLOOR }) {
                        Text(
                            "Layer ${f.layer + 1} head ${f.head + 1}: without it, confidence falls from ${percent(f.confidence)} to ${percent(f.confidenceWithout)}. " +
                                "Its strongest look, ${percent(f.share)} of its attention, is at ${describeSource(state.run, f.source)}.",
                            fontSize = 13.sp, color = Palette.head(f.layer, f.head),
                        )
                    }
                }
                Text("Measured by removing each head for this input. The diagram leaves out parts of the model that also contribute.", fontSize = 12.sp, color = Palette.dim)
            }
        }
        Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            PillButton("Back to the lab", "return to the lab page", Palette.panel) { LabStore.show(Page.LAB) }
            PillButton("Open the evidence", "show the evidence page", Palette.panel) { LabStore.show(Page.EVIDENCE) }
        }
        PillButton("Step inside it in 3D", "open the 3D model volume", Palette.guide, Palette.dark) {
            navigator.openWindowContainer(id = MODEL_VOLUME_ID, tag = MODEL_VOLUME_TAG)
        }
    }
}

@Composable
private fun Step(number: String, text: String) {
    Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
        Box(Modifier.size(26.dp).clip(CircleShape).background(Palette.guide), contentAlignment = Alignment.Center) {
            Text(number, fontSize = 14.sp, fontWeight = FontWeight(700), color = Palette.dark)
        }
        Text(text, modifier = Modifier.weight(1f), fontSize = 14.sp, color = Palette.ink)
    }
}

/**
 * What the console shows while the 3D model is open: a plain dark backdrop, so the model in front of
 * it is easy to read, with the current answer and a way back.
 */
@Composable
internal fun InsideBackdrop() {
    Column(Modifier.fillMaxSize()) {
        Spacer(Modifier.weight(1f))
        Row {
            Spacer(Modifier.weight(1f))
            PillButton("Back to the diagram", "close the 3D model", Palette.guide, Palette.dark) { LabStore.leaveModel() }
        }
    }
}
