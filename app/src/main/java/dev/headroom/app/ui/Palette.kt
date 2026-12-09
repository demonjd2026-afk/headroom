package dev.headroom.app.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.unit.dp

/** Colours shared by the console pages and the 3D volume. */
object Palette {
    // One colour per head, eight in all. No other element uses these colours.
    private val heads = listOf(
        listOf(Color(0xFF2DE2C8), Color(0xFFFF5CA8), Color(0xFFFFD23F), Color(0xFF5AA9FF)), // layer 1
        listOf(Color(0xFFB78CFF), Color(0xFFFF9F45), Color(0xFFB5F05A), Color(0xFFE8C4A2)), // layer 2
    )
    fun head(layer: Int, head: Int): Color = heads[layer][head]
    val correct = Color(0xFF22D46B)
    val wrong = Color(0xFFFF4D5E)
    val off = Color(0xFF64748B)
    val control = Color(0xFF9FB3C8)
    val ink = Color(0xFFF8FAFC)
    val dark = Color(0xFF0B1020)
    val guide = Color(0xFFFFE27A)
    val pulse = Color(0xFFFFFFFF)
    val dim = Color(0xFFDCE4EF)
    val panel = Color(0x33FFFFFF)
    val sheet = Color(0xE60B1020)
}

fun tokenLabel(token: Int): String = if (token == dev.headroom.core.Config.SEP) "|" else token.toString()

/**
 * A dark sheet inset in the window's glass. The glass takes on the brightness of the room, so light
 * text placed straight on it is unreadable in a bright room; the sheet keeps contrast fixed.
 */
fun Modifier.darkSheet(): Modifier = padding(12.dp).clip(RoundedCornerShape(32.dp)).background(Palette.sheet)
