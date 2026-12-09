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

/**
 * Turning the model by dragging. It turns about the vertical axis only: the rows keep their height,
 * so labels never slide into the title, the legend or the controls. Pure maths, so it is unit-tested.
 */
object Turning {
    const val MAX_YAW_DEGREES = 40f
    /** Degrees of turn per unit of drag reported by the system. Tuned on the PICO Emulator. */
    const val DEGREES_PER_UNIT = 0.08f

    fun yaw(dragX: Float): Float = (dragX * DEGREES_PER_UNIT).coerceIn(-MAX_YAW_DEGREES, MAX_YAW_DEGREES)

    /** Rotation of [yawDegrees] about the vertical axis. */
    fun rotation(yawDegrees: Float): Quat {
        val half = Math.toRadians(yawDegrees.toDouble()) / 2
        return Quat(0f, kotlin.math.sin(half).toFloat(), 0f, kotlin.math.cos(half).toFloat())
    }

    /** Where a point of the model is drawn once the model has been turned. */
    fun placed(point: Vec3, yawDegrees: Float): Vec3 = if (yawDegrees == 0f) point else rotation(yawDegrees).rotate(point)
}

/**
 * Pulling a head out by hand. The system reports a drag in display units; this turns it into a
 * movement of the head, and decides on release whether the head was pulled far enough to change
 * places (out of the model, or back into it). Pure maths, so it is unit-tested.
 */
object Pulling {
    /** Display units per metre, measured on the PICO Emulator (a 1200 dp volume is about 1.0 m wide). */
    const val UNITS_PER_METRE = 1200f
    /** A head let go at least this far (in layout metres) from where it rests changes places. */
    const val RELEASE_DISTANCE = 0.09f
    /** A head cannot be dragged further than this from where it rests. The volume also keeps it inside the backdrop: see [within]. */
    const val MAX_DISTANCE = 0.30f

    /** How far the head has moved after a total drag of ([dx], [dy]) display units. Display y points down. */
    fun offset(dx: Float, dy: Float): Vec3 {
        val k = 1f / (UNITS_PER_METRE * BrainLayout.SCENE_SCALE)
        val flat = Vec3(dx * k, -dy * k, 0f)
        val len = flat.length
        val v = if (len <= MAX_DISTANCE) flat else flat * (MAX_DISTANCE / len)
        // A head that is pulled also comes towards the viewer, out of the plane it sat in.
        return Vec3(v.x, v.y, minOf(len, MAX_DISTANCE) * TOWARDS_VIEWER)
    }

    /** Keeps a dragged head at [position] inside the backdrop, whatever it was dragged from. */
    fun within(position: Vec3): Vec3 {
        val x = BrainLayout.BACKDROP_WIDTH / 2 - BrainLayout.HEAD_RADIUS * 2
        val y = BrainLayout.BACKDROP_HEIGHT / 2 - BrainLayout.HEAD_RADIUS * 2
        return Vec3(position.x.coerceIn(-x, x), position.y.coerceIn(-y, y), position.z)
    }

    /** How far a pulled head comes forward, per metre it is moved sideways. */
    const val TOWARDS_VIEWER = 0.6f

    /** Whether a head let go at [offset] changes places. Only the sideways movement counts. */
    fun changesPlaces(offset: Vec3): Boolean = Vec3(offset.x, offset.y, 0f).length >= RELEASE_DISTANCE
}

/**
 * One hand (or mouse pointer) on the model: press, move, let go. Decides whether that was a tap or a
 * drag, so a head can be tapped or pulled with the same finger and neither gesture hides the other.
 * It knows nothing about the display; the volume feeds it raw pointer positions. Unit-tested.
 */
class Grab {
    sealed interface Event {
        /** Pressed and let go without moving: a tap on [target]. */
        data class Tap(val target: String) : Event
        /** Still pressed: moved ([dx], [dy]) since the last report, ([totalX], [totalY]) since the press. */
        data class Drag(val target: String, val dx: Float, val dy: Float, val totalX: Float, val totalY: Float) : Event
        /** Let go after dragging [target]. */
        data class Release(val target: String) : Event
    }

    private var target: String? = null
    private var startX = 0f
    private var startY = 0f
    private var lastX = 0f
    private var lastY = 0f
    private var dragging = false

    /** Feed one pointer sample. [pressed] is whether the pointer is down after this sample. */
    fun sample(name: String?, x: Float, y: Float, pressed: Boolean): Event? {
        val held = target
        if (held == null) {
            if (pressed && name != null) { target = name; startX = x; startY = y; lastX = x; lastY = y; dragging = false }
            return null
        }
        if (!pressed) {
            target = null
            return if (dragging) Event.Release(held) else Event.Tap(held)
        }
        val totalX = x - startX; val totalY = y - startY
        if (!dragging && totalX * totalX + totalY * totalY < SLOP * SLOP) return null
        dragging = true
        val event = Event.Drag(held, x - lastX, y - lastY, totalX, totalY)
        lastX = x; lastY = y
        return event
    }

    /** The system cancelled the gesture: forget it without tapping or releasing anything. */
    fun cancel() { target = null; dragging = false }

    companion object {
        /** Movement below this many display units is a shaky tap, not a drag. */
        const val SLOP = 14f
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
    private const val TOKEN_Y = -0.21f
    private const val OUTPUT_Y = 0.34f

    fun token(position: Int): Vec3 {
        require(position in 0 until Config.SEQ) { "position out of range: $position" }
        return arc(position, Config.SEQ, halfWidth = 0.33f, y = TOKEN_Y, zEnds = 0.17f, bow = 0.12f)
    }

    /** Layer 1 sits just behind the digits; layer 2 sits higher and further back. */
    fun head(layer: Int, head: Int): Vec3 {
        require(layer in 0 until Config.N_LAYERS && head in 0 until Config.N_HEADS) { "no such head" }
        return arc(head, Config.N_HEADS, halfWidth = 0.28f, y = 0.00f + 0.19f * layer, zEnds = 0.08f - 0.22f * layer, bow = 0.05f)
    }

    /** Where the predicted digit for output [slot] appears: top of the volume, at the back. */
    fun output(slot: Int): Vec3 {
        require(slot in 0 until Config.N_DIGITS) { "slot out of range: $slot" }
        return arc(slot, Config.N_DIGITS, halfWidth = 0.24f, y = OUTPUT_Y, zEnds = -0.24f, bow = 0.04f)
    }

    /**
     * The volume is 2100 dp on a side. On the PICO Emulator 1200 dp measured as about 1.0 m, so the
     * volume clips at roughly +-0.875 m. Everything, after [SCENE_SCALE], must stay inside this.
     */
    const val VOLUME_HALF_EXTENT = 0.84f
    const val SCENE_SCALE = 1.25f

    /** Where a viewer stands by default, measured on the emulator: about 1.45 m in front of the centre. */
    const val VIEWER_DISTANCE = 1.45f

    /**
     * A dark, slightly see-through panel behind everything: the room stays visible, and the scene keeps its contrast.
     * It is at the back, so it looks smaller than the digits at the front; it is sized so that, from
     * the default viewpoint, the whole scene still falls inside it.
     */
    val backdrop: Vec3 = Vec3(0f, 0f, -0.44f)
    const val BACKDROP_WIDTH = 1.30f
    const val BACKDROP_HEIGHT = 1.30f

    /** Text and the Back control sit on this plane, just in front of the backdrop. */
    private const val PANEL_Z = -0.40f

    /** Title and current answer on one line, top centre. */
    val header: Vec3 = Vec3(0f, 0.53f, PANEL_Z)

    /** The five-line legend, bottom left of the backdrop. */
    val legend: Vec3 = Vec3(-0.33f, -0.545f, PANEL_Z)

    /**
     * Controls inside the volume, bottom right of the backdrop, so the 3D view works on its own:
     * test the heads that are in on fresh inputs, shuffle the digits, restore every head, and go back. Each is a tappable orb with its name above it.
     */
    const val CONTROL_RADIUS = 0.032f
    val test: Vec3 = Vec3(0.07f, -0.575f, PANEL_Z)
    val shuffle: Vec3 = Vec3(0.22f, -0.575f, PANEL_Z)
    val restore: Vec3 = Vec3(0.37f, -0.575f, PANEL_Z)
    val back: Vec3 = Vec3(0.52f, -0.575f, PANEL_Z)
    val controls: List<Vec3> get() = listOf(test, shuffle, restore, back)

    /**
     * Where a removed head rests: a column down the right edge of the backdrop, outside the model.
     * A head that is taken out visibly leaves the model and waits here until it is put back.
     */
    fun shelf(layer: Int, head: Int): Vec3 {
        require(layer in 0 until Config.N_LAYERS && head in 0 until Config.N_HEADS) { "no such head" }
        return Vec3(0.50f, 0.28f - 0.082f * (layer * Config.N_HEADS + head), SHELF_Z)
    }

    /** The shelf stands in front of the backdrop, level with the middle of the model, so a removed head stays a solid thing in space. */
    private const val SHELF_Z = -0.24f

    /** The caption above the shelf. */
    val shelfCaption = Vec3(0.47f, 0.36f, SHELF_Z)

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
