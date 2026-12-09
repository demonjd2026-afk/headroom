package dev.headroom.core

import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sqrt

data class Vec3(val x: Float, val y: Float, val z: Float) {
    operator fun plus(o: Vec3) = Vec3(x + o.x, y + o.y, z + o.z)
    operator fun minus(o: Vec3) = Vec3(x - o.x, y - o.y, z - o.z)
    operator fun times(s: Float) = Vec3(x * s, y * s, z * s)
    val length: Float get() = sqrt(x * x + y * y + z * z)
}

/** Unit quaternion, components in x, y, z, w order. */
data class Quat(val x: Float, val y: Float, val z: Float, val w: Float) {
    fun rotate(v: Vec3): Vec3 {
        // v' = v + 2w(q x v) + 2 q x (q x v)
        val cx = y * v.z - z * v.y; val cy = z * v.x - x * v.z; val cz = x * v.y - y * v.x
        val dx = y * cz - z * cy; val dy = z * cx - x * cz; val dz = x * cy - y * cx
        return Vec3(v.x + 2 * (w * cx + dx), v.y + 2 * (w * cy + dy), v.z + 2 * (w * cz + dz))
    }
}

/** Turning the model by dragging: how far it turns, and its limits. Pure maths, so it is unit-tested. */
object Turning {
    const val MAX_YAW_DEGREES = 35f
    const val MAX_PITCH_DEGREES = 14f
    /** Degrees of turn per unit of drag reported by the system. Tuned on the PICO Emulator. */
    const val DEGREES_PER_UNIT = 0.08f

    fun yaw(dragX: Float): Float = (dragX * DEGREES_PER_UNIT).coerceIn(-MAX_YAW_DEGREES, MAX_YAW_DEGREES)
    fun pitch(dragY: Float): Float = (dragY * DEGREES_PER_UNIT).coerceIn(-MAX_PITCH_DEGREES, MAX_PITCH_DEGREES)

    /** How far the model comes forward at full turn, so its back never passes through the backdrop. */
    const val FORWARD = 0.12f

    fun forward(yawDegrees: Float, pitchDegrees: Float): Float =
        FORWARD * maxOf(kotlin.math.abs(yawDegrees) / MAX_YAW_DEGREES, kotlin.math.abs(pitchDegrees) / MAX_PITCH_DEGREES).coerceAtMost(1f)

    /** Where a point of the model is drawn once the model has been turned. */
    fun placed(point: Vec3, yawDegrees: Float, pitchDegrees: Float): Vec3 =
        rotation(yawDegrees, pitchDegrees).rotate(point) + Vec3(0f, 0f, forward(yawDegrees, pitchDegrees))

    /** Rotation of [yawDegrees] about the vertical axis, then [pitchDegrees] about the horizontal one. */
    fun rotation(yawDegrees: Float, pitchDegrees: Float): Quat {
        val y = Math.toRadians(yawDegrees.toDouble()) / 2; val x = Math.toRadians(pitchDegrees.toDouble()) / 2
        val cy = kotlin.math.cos(y).toFloat(); val sy = kotlin.math.sin(y).toFloat()
        val cx = kotlin.math.cos(x).toFloat(); val sx = kotlin.math.sin(x).toFloat()
        // q = qYaw * qPitch
        return Quat(cy * sx, sy * cx, -sy * sx, cy * cx)
    }
}

/** Placement of a unit-height cylinder (axis +Y, centred on its origin) so it spans two points. */
data class BeamPose(val center: Vec3, val rotation: Quat, val length: Float)

object Beams {
    fun between(a: Vec3, b: Vec3): BeamPose {
        val d = b - a
        val len = d.length
        if (len < 1e-6f) return BeamPose(a, Quat(0f, 0f, 0f, 1f), 0f)
        val ux = d.x / len; val uy = d.y / len; val uz = d.z / len
        // shortest rotation taking (0,1,0) to u
        val rot = if (uy < -0.99999f) {
            Quat(1f, 0f, 0f, 0f) // 180 degrees about X
        } else {
            val s = sqrt((1f + uy) * 2f)
            Quat(uz / s, 0f, -ux / s, s / 2f)
        }
        return BeamPose((a + b) * 0.5f, rot, len)
    }
}

/**
 * Where everything sits inside the model volume, in metres, origin at the volume centre.
 * Tokens stand on a shallow arc at the bottom; each layer's four heads float on an arc above them.
 */
object BrainLayout {
    const val HALF_EXTENT = 0.65f // layout units; see VOLUME_HALF_EXTENT for the real clip limit
    const val TOKEN_RADIUS = 0.022f
    const val OUTPUT_RADIUS = 0.028f
    const val HEAD_RADIUS = 0.034f
    private const val TOKEN_Y = -0.24f
    private const val OUTPUT_Y = 0.28f

    fun token(position: Int): Vec3 {
        require(position in 0 until Config.SEQ) { "position out of range: $position" }
        return arc(position, Config.SEQ, halfWidth = 0.33f, y = TOKEN_Y, zEnds = 0.20f, bow = 0.12f)
    }

    /** Layer 1 sits just behind the digits; layer 2 sits higher and further back. */
    fun head(layer: Int, head: Int): Vec3 {
        require(layer in 0 until Config.N_LAYERS && head in 0 until Config.N_HEADS) { "no such head" }
        return arc(head, Config.N_HEADS, halfWidth = 0.24f, y = -0.03f + 0.19f * layer, zEnds = 0.04f - 0.16f * layer, bow = 0.05f)
    }

    /** Where the predicted digit for output [slot] appears: top of the volume, at the back. */
    fun output(slot: Int): Vec3 {
        require(slot in 0 until Config.N_DIGITS) { "slot out of range: $slot" }
        return arc(slot, Config.N_DIGITS, halfWidth = 0.20f, y = OUTPUT_Y, zEnds = -0.24f, bow = 0.04f)
    }

    /**
     * The volume is 1800 dp on a side. On the PICO Emulator 1200 dp measured as about 1.0 m, so the
     * volume clips at roughly +-0.75 m. Everything, after [SCENE_SCALE], must stay inside this.
     */
    const val VOLUME_HALF_EXTENT = 0.72f
    const val SCENE_SCALE = 1.1f

    /** Where a viewer stands by default, measured on the emulator: about 1.45 m in front of the centre. */
    const val VIEWER_DISTANCE = 1.45f

    /**
     * A solid dark panel behind everything, so the scene never depends on the room for contrast.
     * It is at the back, so it looks smaller than the digits at the front; it is sized so that, from
     * the default viewpoint, the whole scene still falls inside it.
     */
    val backdrop: Vec3 = Vec3(0f, -0.06f, -0.36f)
    const val BACKDROP_WIDTH = 1.30f
    const val BACKDROP_HEIGHT = 1.12f

    /** Text and the Back control sit on this plane, just in front of the backdrop. */
    private const val PANEL_Z = -0.30f

    /** Title and current answer on one line, top centre. */
    val header: Vec3 = Vec3(0f, 0.42f, PANEL_Z)

    /** The three-line legend, bottom left of the backdrop. */
    val legend: Vec3 = Vec3(-0.27f, -0.50f, PANEL_Z)

    /**
     * Controls inside the volume, bottom right of the backdrop, so the 3D view works on its own:
     * shuffle the digits, restore every head, and go back. Each is a tappable orb with its name above it.
     */
    const val CONTROL_RADIUS = 0.032f
    val shuffle: Vec3 = Vec3(0.20f, -0.52f, PANEL_Z)
    val restore: Vec3 = Vec3(0.36f, -0.52f, PANEL_Z)
    val back: Vec3 = Vec3(0.52f, -0.52f, PANEL_Z)
    val controls: List<Vec3> get() = listOf(shuffle, restore, back)

    /**
     * Where a removed head rests: a column down the right edge of the backdrop, outside the model.
     * A head that is taken out visibly leaves the model and waits here until it is put back.
     */
    fun shelf(layer: Int, head: Int): Vec3 {
        require(layer in 0 until Config.N_LAYERS && head in 0 until Config.N_HEADS) { "no such head" }
        return Vec3(0.56f, 0.28f - 0.082f * (layer * Config.N_HEADS + head), PANEL_Z + 0.04f)
    }

    /** The caption above the shelf. */
    val shelfCaption = Vec3(0.56f, 0.355f, PANEL_Z + 0.04f)

    /** Where a head is drawn while it is [present] (1 = in the model, 0 = on the shelf). */
    fun headAt(layer: Int, head: Int, present: Float): Vec3 = when {
        present >= 1f -> head(layer, head)
        present <= 0f -> shelf(layer, head)
        else -> Motion.lerp(shelf(layer, head), head(layer, head), present)
    }

    /** Points on an arc that bows away from the viewer (+z is toward the viewer). */
    private fun arc(i: Int, n: Int, halfWidth: Float, y: Float, zEnds: Float, bow: Float): Vec3 {
        val u = if (n == 1) 0f else i.toFloat() / (n - 1) * 2f - 1f // -1..1
        return Vec3(u * halfWidth, y, zEnds - bow * cos(u * PI.toFloat() / 2f))
    }
}

/** Maps an attention weight to how a beam is drawn. Linear, so brightness is the number itself. */
object BeamStyle {
    const val PULSE_MIN_WEIGHT = 0.12f // only beams at least this strong carry a moving pulse
    const val PULSE_RADIUS = 0.009f
    const val MIN_VISIBLE = 0.02f // weights below this are not drawn at all
    const val MAX_RADIUS = 0.007f
    fun visible(weight: Float): Boolean = weight >= MIN_VISIBLE
    fun radius(weight: Float): Float = MAX_RADIUS * weight.coerceIn(0f, 1f)
    fun opacity(weight: Float): Float = (0.15f + 0.85f * weight).coerceIn(0f, 1f)
}
