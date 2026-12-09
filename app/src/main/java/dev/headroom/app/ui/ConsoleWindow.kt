package dev.headroom.app.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.pico.spatial.ui.design.Button
import com.pico.spatial.ui.design.ButtonDefaults
import com.pico.spatial.ui.design.Text
import com.pico.spatial.ui.platform.containers.LocalSpatialNavigator
import dev.headroom.app.LabStore
import dev.headroom.app.MODEL_VOLUME_ID
import dev.headroom.app.MODEL_VOLUME_TAG
import dev.headroom.app.Page
import dev.headroom.core.Config
import dev.headroom.core.GuideStep
import dev.headroom.core.LabAction
import dev.headroom.core.LabState


@Composable
fun ConsoleWindow(modifier: Modifier = Modifier) {
    val state = LabStore.state
    val navigator = LocalSpatialNavigator.current
    // A relaunch can leave the previous session's model volume behind. Close it once, when the console
    // first appears, so every launch starts clean.
    LaunchedEffect(Unit) {
        runCatching { navigator.closeWindowContainer(MODEL_VOLUME_ID, MODEL_VOLUME_TAG) }
        LabStore.closeModel = { navigator.closeWindowContainer(MODEL_VOLUME_ID, MODEL_VOLUME_TAG) }
    }
    Column(modifier = modifier.darkSheet().padding(32.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
        if (state == null) {
            Text("Headroom", fontSize = 34.sp, fontWeight = FontWeight(700), color = Palette.ink)
            Text(LabStore.error ?: "Loading the model.", fontSize = 20.sp, color = Palette.wrong)
        } else if (LabStore.modelOpen) {
            // The 3D model is drawn in front of this window, so the window becomes its plain backdrop.
            InsideBackdrop()
        } else {
            Text("Headroom", fontSize = 34.sp, fontWeight = FontWeight(700), color = Palette.ink)
            // The evidence page needs the full height, so the tagline is shown on the other two pages only.
            if (LabStore.page != Page.EVIDENCE) {
                Text(
                    "A real two-layer transformer that sorts six digits. Take a head out and watch what breaks.",
                    fontSize = 16.sp, color = Palette.dim,
                )
            }
            when (LabStore.page) {
                Page.EVIDENCE -> {
                    GuideStrip(state)
                    EvidencePage(state)
                }
                Page.MODEL -> {
                    GuideStrip(state)
                    ModelPage(state)
                }
                Page.LAB -> {
                    GuideStrip(state)
                    LabPage(state)
                }
            }
        }
    }
}

/** The lab: choose digits, read the answer, remove heads, and see where each head looks. */
@Composable
private fun LabPage(state: LabState) {
    Row(horizontalArrangement = Arrangement.spacedBy(32.dp)) {
        Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(20.dp)) {
            DigitRow(state)
            OutputRow(state)
        }
        Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(20.dp)) {
            HeadGrid(state)
            WindowButtons()
        }
    }
    AttentionMaps(state)
}

/** One instruction at a time, until the viewer has watched the model fail and seen why. */
@Composable
internal fun GuideStrip(state: LabState) {
    val wrong = state.run.slots.filter { !it.correct }
    // On the model page there is no Shuffle, so the first step is skipped there.
    val step = LabStore.guide.step.let { if (it == GuideStep.CHANGE_DIGITS && LabStore.page == Page.MODEL) GuideStep.REMOVE_HEAD else it }
    val sorted = state.run.allCorrect
    // The evidence page has no Shuffle or diagram, so the early steps are replaced by what can be done here.
    val early = step == GuideStep.CHANGE_DIGITS || step == GuideStep.OPEN_MODEL || step == GuideStep.REMOVE_HEAD
    val text = if (LabStore.page == Page.EVIDENCE && early) {
        "Tap a bar to take that head out, then press Test 500 to check the number on this device."
    } else when (step) {
        GuideStep.CHANGE_DIGITS -> "Start here: press Shuffle to give the model six new digits."
        GuideStep.OPEN_MODEL -> (if (sorted) "It sorted them. " else "") + "Press See how it works."
        GuideStep.REMOVE_HEAD -> "Now break it: remove Layer 1 head 4, the blue one."
        GuideStep.OPEN_EVIDENCE ->
            if (wrong.isEmpty()) "This input survived. Shuffle to find one that breaks, or press Open the evidence."
            else "It is ${(wrong.maxOf { it.confidence } * 100).toInt()}% sure, and it is wrong. Press Open the evidence to see how much each head matters."
        GuideStep.CHALLENGE ->
            if (LabStore.page == Page.EVIDENCE) "Your turn: find a head the model barely needs. Leave exactly one head out (tap its bar), then press Test 500. Aim for 90% or more."
            else "Your turn: find a head the model barely needs. Open the evidence, leave exactly one head out and test it."
        GuideStep.DONE -> "You found one: the model still sorts over 90% without that head. Not every head matters equally. Explore freely."
    }
    Box(Modifier.clip(RoundedCornerShape(14.dp)).background(Palette.guide).padding(horizontal = 18.dp, vertical = 10.dp)) {
        Text(text, fontSize = 17.sp, fontWeight = FontWeight(600), color = Palette.dark)
    }
}

@Composable
private fun DigitRow(state: LabState) {
    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Text("Your six digits", fontSize = 16.sp, color = Palette.dim)
        Row(horizontalArrangement = Arrangement.spacedBy(10.dp), verticalAlignment = Alignment.CenterVertically) {
            state.digits.forEachIndexed { i, d ->
                Column(horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    SmallButton("+", "increase digit ${i + 1}") { LabStore.dispatch(LabAction.SetDigit(i, (d + 1) % 10)) }
                    Text(d.toString(), fontSize = 36.sp, fontWeight = FontWeight(700), color = Palette.ink)
                    SmallButton("-", "decrease digit ${i + 1}") { LabStore.dispatch(LabAction.SetDigit(i, (d + 9) % 10)) }
                }
            }
            Spacer(Modifier.width(8.dp))
            PillButton("Shuffle", "shuffle digits", Palette.panel) { LabStore.dispatch(LabAction.Shuffle(System.nanoTime())) }
        }
    }
}

@Composable
private fun OutputRow(state: LabState) {
    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        val verdict = if (state.run.allCorrect) "sorted correctly" else "${state.run.correctCount} of ${Config.N_DIGITS} correct"
        Text("The model's answer: $verdict. Tap a slot to inspect it.", fontSize = 16.sp, color = Palette.dim)
        Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            state.run.slots.forEachIndexed { i, slot ->
                val tint = if (slot.correct) Palette.correct else Palette.wrong
                val focused = i == state.focusSlot
                Button(
                    modifier = Modifier.size(width = 84.dp, height = 84.dp)
                        .semantics { contentDescription = "output slot ${i + 1}" },
                    colors = ButtonDefaults.buttonColors(
                        containerColor = tint.copy(alpha = if (focused) 0.95f else 0.45f),
                        contentColor = Palette.ink,
                    ),
                    onClick = { LabStore.dispatch(LabAction.Focus(i)) },
                ) {
                    Column(horizontalAlignment = Alignment.CenterHorizontally) {
                        Text(tokenLabel(slot.predicted), fontSize = 30.sp, fontWeight = FontWeight(700))
                        Text("${(slot.confidence * 100).toInt()}%", fontSize = 13.sp)
                    }
                }
            }
        }
    }
}

@Composable
private fun HeadGrid(state: LabState) {
    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Text(
            "Attention heads, layer 1 then layer 2: ${state.mask.activeCount} of ${Config.N_LAYERS * Config.N_HEADS} running. Tap to remove or restore.",
            fontSize = 16.sp, color = Palette.dim,
        )
        for (l in 0 until Config.N_LAYERS) {
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                for (h in 0 until Config.N_HEADS) {
                    val on = state.mask[l, h]
                    PillButton(
                        text = "L${l + 1} head ${h + 1}" + if (on) "" else " off",
                        description = "toggle layer ${l + 1} head ${h + 1}",
                        container = if (on) Palette.head(l, h) else Palette.off.copy(alpha = 0.3f),
                        content = if (on) Palette.dark else Palette.dim,
                    ) { LabStore.dispatch(LabAction.ToggleHead(l, h)) }
                }
            }
        }
        if (!state.mask.isFull) {
            PillButton("Restore all heads", "restore all heads", Palette.panel) { LabStore.dispatch(LabAction.RestoreHeads) }
        }
    }
}

/**
 * The same attention weights the beams show, as two small heat maps side by side: one row per head,
 * one cell per position the model can see. Cell brightness is the weight itself, drawn linearly.
 */
@Composable
private fun AttentionMaps(state: LabState) {
    val query = state.run.queryPosition(state.focusSlot)
    val tokens = state.run.inputTokens
    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
        Text(
            "Where each head looks while the model writes slot ${state.focusSlot + 1}. A brighter cell means more attention. " +
                "This describes the model; it is not a full explanation of the answer.",
            fontSize = 14.sp, color = Palette.dim,
        )
        Row(horizontalArrangement = Arrangement.spacedBy(32.dp)) {
            for (l in 0 until Config.N_LAYERS) {
                Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(3.dp)) {
                    Row(horizontalArrangement = Arrangement.spacedBy(3.dp), verticalAlignment = Alignment.CenterVertically) {
                        Text("Layer ${l + 1}", modifier = Modifier.width(64.dp), fontSize = 15.sp, fontWeight = FontWeight(700), color = Palette.ink)
                        for (p in 0 until Config.SEQ) {
                            Box(Modifier.size(width = 40.dp, height = 22.dp), contentAlignment = Alignment.Center) {
                                Text(if (p <= query) tokenLabel(tokens[p]) else "", fontSize = 15.sp, fontWeight = FontWeight(700), color = Palette.ink)
                            }
                        }
                    }
                    for (h in 0 until Config.N_HEADS) {
                        val on = state.mask[l, h]
                        Row(horizontalArrangement = Arrangement.spacedBy(3.dp), verticalAlignment = Alignment.CenterVertically) {
                            Text(
                                if (on) "head ${h + 1}" else "off",
                                modifier = Modifier.width(64.dp), fontSize = 15.sp, fontWeight = FontWeight(600),
                                color = if (on) Palette.head(l, h) else Palette.off,
                            )
                            for (p in 0 until Config.SEQ) {
                                val cell = when {
                                    p > query -> Color.Transparent
                                    !on -> Palette.off.copy(alpha = 0.18f)
                                    else -> Palette.head(l, h).copy(alpha = 0.08f + 0.92f * state.run.trace.attention(l, h, query, p))
                                }
                                Box(Modifier.size(width = 40.dp, height = 30.dp).clip(RoundedCornerShape(6.dp)).background(cell))
                            }
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun WindowButtons() {
    Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
        PillButton("See how it works", "show the model page", Palette.guide, Palette.dark) { LabStore.show(Page.MODEL) }
        PillButton("Open the evidence", "show the evidence page", Palette.panel) { LabStore.show(Page.EVIDENCE) }
    }
}

@Composable
internal fun PillButton(text: String, description: String, container: Color, content: Color = Palette.ink, onClick: () -> Unit) {
    Button(
        modifier = Modifier.semantics { contentDescription = description }.clip(RoundedCornerShape(28.dp)),
        colors = ButtonDefaults.buttonColors(containerColor = container, contentColor = content),
        onClick = onClick,
    ) { Text(text, fontSize = 16.sp, fontWeight = FontWeight(600), color = content) }
}

@Composable
private fun SmallButton(text: String, description: String, onClick: () -> Unit) {
    Button(
        modifier = Modifier.size(56.dp).semantics { contentDescription = description },
        colors = ButtonDefaults.buttonColors(containerColor = Palette.panel, contentColor = Palette.ink),
        onClick = onClick,
    ) { Text(text, fontSize = 22.sp) }
}

@Composable
internal fun Card(modifier: Modifier = Modifier, content: @Composable () -> Unit) {
    Box(modifier.clip(RoundedCornerShape(20.dp)).background(Palette.panel).padding(20.dp)) { content() }
}
