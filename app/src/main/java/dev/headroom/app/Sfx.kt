package dev.headroom.app

import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.os.Handler
import android.os.HandlerThread
import android.util.Log
import dev.headroom.core.Cue
import dev.headroom.core.Tones
import dev.headroom.core.Tones.Note

/** Interface sounds, synthesized in code. A sound that cannot play is skipped; it never breaks the app. */
enum class Sound(internal val notes: List<Note>) {
    TAP(listOf(Note(880f, 0.05f))),
    REMOVE(listOf(Note(523.25f, 0.09f), Note(392f, 0.14f))),
    RESTORE(listOf(Note(392f, 0.09f), Note(523.25f, 0.16f))),
    WRONG(listOf(Note(196f, 0.12f), Note(155.56f, 0.24f))),
    REMOVE_THEN_WRONG(REMOVE.notes + WRONG.notes);

    companion object {
        /** The sound for a cue chosen (and tested) in the core module. */
        fun of(cue: Cue): Sound = when (cue) {
            Cue.TAP -> TAP
            Cue.REMOVE -> REMOVE
            Cue.RESTORE -> RESTORE
            Cue.WRONG -> WRONG
            Cue.REMOVE_THEN_WRONG -> REMOVE_THEN_WRONG
        }
    }
}

object Sfx {
    private val pcm = HashMap<Sound, ShortArray>()

    // All audio work happens on this thread. The UI thread only posts a request, so a slow or missing
    // audio device can never delay a button press.
    private val worker: Handler? = try {
        HandlerThread("headroom-sfx").apply { start() }.let { Handler(it.looper) }
    } catch (e: Exception) {
        Log.w("Headroom", "sound disabled", e)
        null
    }

    fun play(sound: Sound) {
        worker?.post { playNow(sound) }
    }

    private fun playNow(sound: Sound) {
        try {
            val data = pcm.getOrPut(sound) { Tones.render(sound.notes) }
            val track = AudioTrack.Builder()
                .setAudioAttributes(
                    AudioAttributes.Builder()
                        .setUsage(AudioAttributes.USAGE_ASSISTANCE_SONIFICATION)
                        .setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION)
                        .build()
                )
                .setAudioFormat(
                    AudioFormat.Builder()
                        .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                        .setSampleRate(Tones.SAMPLE_RATE)
                        .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                        .build()
                )
                .setTransferMode(AudioTrack.MODE_STATIC)
                .setBufferSizeInBytes(data.size * 2)
                .build()
            track.write(data, 0, data.size)
            track.play()
            // Release after the sound has finished, whether or not the device reports completion.
            worker?.postDelayed({ runCatching { track.release() } }, data.size * 1000L / Tones.SAMPLE_RATE + 300L)
        } catch (e: Throwable) {
            Log.w("Headroom", "sound skipped", e)
        }
    }
}
