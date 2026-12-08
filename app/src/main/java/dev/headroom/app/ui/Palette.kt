package dev.headroom.app.ui

import androidx.compose.ui.graphics.Color

/** One hue per head index; the same colour is used for a head in the console and in the volume. */
object Palette {
    val heads = listOf(Color(0xFF5EEAD4), Color(0xFFF472B6), Color(0xFFFDE68A), Color(0xFF93C5FD))
    val correct = Color(0xFF4ADE80)
    val wrong = Color(0xFFF87171)
    val off = Color(0xFF64748B)
    val ink = Color(0xFFF8FAFC)
    val dim = Color(0xFFCBD5E1)
    val panel = Color(0x33000000)
}

fun tokenLabel(token: Int): String = if (token == dev.headroom.core.Config.SEP) "|" else token.toString()
