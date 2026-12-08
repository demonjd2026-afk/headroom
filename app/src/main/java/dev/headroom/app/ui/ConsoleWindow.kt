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
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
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
import dev.headroom.app.EVIDENCE_WINDOW_ID
import dev.headroom.app.LabStore
import dev.headroom.app.MODEL_VOLUME_ID
import dev.headroom.core.Config
import dev.headroom.core.LabAction
import dev.headroom.core.LabState

private const val SINGLETON_TAG = "main"

@Composable
fun ConsoleWindow(modifier: Modifier = Modifier) {
    val state = LabStore.state
    Column(modifier = modifier.padding(40.dp), verticalArrangement = Arrangement.spacedBy(18.dp)) {
        Text("Headroom", fontSize = 40.sp, fontWeight = FontWeight(700), color = Palette.ink)
        Text(
            "A real two-layer transformer that sorts six digits. Take a head out and watch what breaks.",
            fontSize = 18.sp, color = Palette.dim,
        )
        if (state == null) {
            Text(LabStore.error ?: "Loading the model.", fontSize = 20.sp, color = Palette.wrong)
        } else {
            DigitRow(state)
            OutputRow(state)
            HeadGrid(state)
            WindowButtons()
            Text(
                "Beams show where each head looks. That is a description of the model, not a full " +
                    "explanation of its answer. The Evidence window has the measurements.",
                fontSize = 14.sp, color = Palette.dim,
            )
        }
    }
}

@Composable
private fun DigitRow(state: LabState) {
    var shuffles by remember { mutableLongStateOf(1L) }
    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Text("Your six digits", fontSize = 16.sp, color = Palette.dim)
        Row(horizontalArrangement = Arrangement.spacedBy(14.dp), verticalAlignment = Alignment.CenterVertically) {
            state.digits.forEachIndexed { i, d ->
                Column(horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    SmallButton("+", "increase digit ${i + 1}") { LabStore.dispatch(LabAction.SetDigit(i, (d + 1) % 10)) }
                    Text(d.toString(), fontSize = 36.sp, fontWeight = FontWeight(700), color = Palette.ink)
                    SmallButton("-", "decrease digit ${i + 1}") { LabStore.dispatch(LabAction.SetDigit(i, (d + 9) % 10)) }
                }
            }
            Spacer(Modifier.width(24.dp))
            PillButton("Shuffle", "shuffle digits", Palette.panel) { LabStore.dispatch(LabAction.Shuffle(shuffles++)) }
        }
    }
}

@Composable
private fun OutputRow(state: LabState) {
    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        val verdict = if (state.run.allCorrect) "sorted correctly" else "${state.run.correctCount} of ${Config.N_DIGITS} correct"
        Text("The model's answer: $verdict. Tap a slot to inspect it.", fontSize = 16.sp, color = Palette.dim)
        Row(horizontalArrangement = Arrangement.spacedBy(14.dp)) {
            state.run.slots.forEachIndexed { i, slot ->
                val tint = if (slot.correct) Palette.correct else Palette.wrong
                val focused = i == state.focusSlot
                Button(
                    modifier = Modifier.size(width = 104.dp, height = 84.dp)
                        .semantics { contentDescription = "output slot ${i + 1}" },
                    colors = ButtonDefaults.buttonColors(
                        containerColor = tint.copy(alpha = if (focused) 0.55f else 0.22f),
                        contentColor = Palette.ink,
                    ),
                    onClick = { LabStore.dispatch(LabAction.Focus(i)) },
                ) {
                    Column(horizontalAlignment = Alignment.CenterHorizontally) {
                        Text(tokenLabel(slot.predicted), fontSize = 30.sp, fontWeight = FontWeight(700))
                        Text("${(slot.confidence * 100).toInt()}% sure", fontSize = 12.sp)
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
            "Attention heads: ${state.mask.activeCount} of ${Config.N_LAYERS * Config.N_HEADS} running. Tap to remove or restore.",
            fontSize = 16.sp, color = Palette.dim,
        )
        for (l in 0 until Config.N_LAYERS) {
            Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                for (h in 0 until Config.N_HEADS) {
                    val on = state.mask[l, h]
                    PillButton(
                        text = "Layer ${l + 1} head ${h + 1}" + if (on) "" else " (removed)",
                        description = "toggle layer ${l + 1} head ${h + 1}",
                        container = if (on) Palette.heads[h].copy(alpha = 0.45f) else Palette.off.copy(alpha = 0.25f),
                    ) { LabStore.dispatch(LabAction.ToggleHead(l, h)) }
                }
            }
        }
        if (!state.mask.isFull) {
            PillButton("Restore all heads", "restore all heads", Palette.panel) { LabStore.dispatch(LabAction.RestoreHeads) }
        }
    }
}

@Composable
private fun WindowButtons() {
    val navigator = LocalSpatialNavigator.current
    Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
        PillButton("Open the model", "open the model volume", Palette.panel) {
            navigator.openWindowContainer(id = MODEL_VOLUME_ID, tag = SINGLETON_TAG)
        }
        PillButton("Open the evidence", "open the evidence window", Palette.panel) {
            navigator.openWindowContainer(id = EVIDENCE_WINDOW_ID, tag = SINGLETON_TAG)
        }
    }
}

@Composable
internal fun PillButton(text: String, description: String, container: Color, onClick: () -> Unit) {
    Button(
        modifier = Modifier.semantics { contentDescription = description }.clip(RoundedCornerShape(28.dp)),
        colors = ButtonDefaults.buttonColors(containerColor = container, contentColor = Palette.ink),
        onClick = onClick,
    ) { Text(text, fontSize = 16.sp) }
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
