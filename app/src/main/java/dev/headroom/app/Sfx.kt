package dev.headroom.app

import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.util.Log
import dev.headroom.core.Tones
import dev.headroom.core.Tones.Note

/** Interface sounds, synthesized in code. A sound that cannot play is skipped; it never breaks the app. */
enum class Sound(internal val notes: List<Note>) {
    TAP(listOf(Note(880f, 0.05f))),
    REMOVE(listOf(Note(523.25f, 0.09f), Note(392f, 0.14f))),
    RESTORE(listOf(Note(392f, 0.09f), Note(523.25f, 0.16f))),
    WRONG(listOf(Note(196f, 0.12f), Note(155.56f, 0.24f))),
    REMOVE_THEN_WRONG(REMOVE.notes + WRONG.notes),
}

object Sfx {
    private val pcm = HashMap<Sound, ShortArray>()

    fun play(sound: Sound) {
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
            track.setNotificationMarkerPosition(data.size - 1)
            track.setPlaybackPositionUpdateListener(object : AudioTrack.OnPlaybackPositionUpdateListener {
                override fun onMarkerReached(t: AudioTrack) = t.release()
                override fun onPeriodicNotification(t: AudioTrack) = Unit
            })
            track.play()
        } catch (e: Exception) {
            Log.w("Headroom", "sound skipped", e)
        }
    }
}
