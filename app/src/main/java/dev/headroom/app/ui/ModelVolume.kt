package dev.headroom.app.ui

import android.os.SystemClock
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.ui.draw.clip
import androidx.compose.ui.unit.dp
import androidx.compose.foundation.layout.Column
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.remember
import androidx.compose.runtime.withFrameNanos
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.lerp
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.sp
import com.pico.spatial.core.ecs.CollisionComponent
import com.pico.spatial.core.ecs.Entity
import com.pico.spatial.core.ecs.HoverEffectComponent
import com.pico.spatial.core.ecs.InteractableComponent
import com.pico.spatial.core.ecs.ModelEntity
import com.pico.spatial.core.ecs.TransformComponent
import com.pico.spatial.core.ecs.resource.BlendingMode
import com.pico.spatial.core.ecs.resource.MeshResource
import com.pico.spatial.core.ecs.resource.PhysicsMaterialResource
import com.pico.spatial.core.ecs.resource.ShapeResource
import com.pico.spatial.core.ecs.resource.UnlitMaterial
import com.pico.spatial.core.math.Color4
import com.pico.spatial.core.math.Quat
import com.pico.spatial.core.math.Vector3
import com.pico.spatial.ui.design.Text
import com.pico.spatial.ui.foundation.content.SpatialView
import com.pico.spatial.ui.foundation.gesture.TargetEntity
import com.pico.spatial.ui.foundation.gesture.detectSpatialPointerEvent
import dev.headroom.app.LabStore
import dev.headroom.core.BeamStyle
import dev.headroom.core.Beams
import dev.headroom.core.BrainLayout
import dev.headroom.core.Config
import dev.headroom.core.Grab
import dev.headroom.core.LabAction
import dev.headroom.core.LabState
import dev.headroom.core.GuideStep
import dev.headroom.core.GuideText
import dev.headroom.core.HeadCosts
import dev.headroom.core.Motion
import dev.headroom.core.Place
import dev.headroom.core.Pulling
import dev.headroom.core.Turning
import dev.headroom.core.Vec3
import kotlin.coroutines.cancellation.CancellationException
import kotlin.math.abs
import kotlinx.coroutines.delay

private const val HEAD_PREFIX = "head:"
private const val BACK_NAME = "back"
private const val SHUFFLE_NAME = "shuffle"
private const val RESTORE_NAME = "restore"
private const val OUT_PREFIX = "out:"
private const val PANEL_NAME = "panel"
private const val TEST_NAME = "test"
private const val FEED_MIN = 0.25f // a layer-2 head must change by at least a quarter for the link to be drawn
private const val FEED_SHOWN = 4 // how many links are drawn at once
private const val FEED_WIDTH = 0.6f // links between layers are drawn thinner than attention beams
private const val BACKDROP_OPACITY = 0.8f
private const val SHINE_OPACITY = 0.45f
private const val SWAY_DEGREES = 7f
private const val SWAY_RATE = 0.45f // radians per second: one gentle sway every 14 seconds

/** Where a head's name sits: above the orb while it is in the model, to its left while it is on the shelf. */
private val HEAD_LABEL_IN = Vec3(0f, BrainLayout.HEAD_RADIUS * 0.9f * 2.4f, 0f)
private val HEAD_LABEL_OUT = Vec3(-0.115f, 0f, 0f)
private const val HEADS = Config.N_LAYERS * Config.N_HEADS

/**
 * The model as a volume with real depth. Front and low: the 12 digits the model reads. Behind them:
 * layer 1's four attention heads, then layer 2's, each further back and higher. Top and back: the six
 * digits it writes. For the answer in focus, a beam from a digit to a head is that head's attention
 * weight, drawn linearly. Pulses of light travel digit to head to answer along the strong beams.
 * Tap a head to take it out: it leaves the model for a shelf at the side and the model runs again
 * without it. Drag the dark panel to turn the model and see its depth; tap the panel to face front again.
 */
@Composable
fun ModelVolume(modifier: Modifier = Modifier) {
    val state = LabStore.state
    val context = LocalContext.current
    val scene = remember { BrainScene() }
    val grab = remember { Grab() }
    val pressedAt = remember { longArrayOf(0L) } // when the last pressed sample arrived; 0 while nothing is pressed
    DisposableEffect(Unit) {
        LabStore.onModelShown(true)
        onDispose {
            scene.dispose()
            LabStore.onModelShown(false)
        }
    }

    // One frame loop drives every animation. It reads the store directly, so it never recomposes the UI.
    LaunchedEffect(scene) {
        fun draw(seconds: Float) {
            // If the hand leaves the volume while holding a head, no "let go" ever arrives. Put the head back
            // where it was; a head only changes places when the viewer actually lets go of it.
            if (scene.abandoned()) {
                grab.cancel()
                scene.letGo()
            }
            // The same for any press whose release never arrived: forget it, so the next tap is read as a tap.
            if (pressedAt[0] != 0L && SystemClock.uptimeMillis() - pressedAt[0] > 3000) { grab.cancel(); pressedAt[0] = 0L }
            LabStore.state?.let { scene.frame(it, seconds) }
        }
        try {
            val start = withFrameNanos { it }
            while (true) withFrameNanos { now -> draw((now - start) / 1e9f) }
        } catch (e: CancellationException) {
            throw e
        } catch (e: IllegalStateException) {
            // Only the "no frame clock" case is recoverable; anything else is a real error.
            if (e.message?.contains("MonotonicFrameClock") != true) throw e
            // No frame clock in this container: fall back to a plain 60 Hz timer.
            val start = System.nanoTime()
            while (true) { delay(16); draw((System.nanoTime() - start) / 1e9f) }
        }
    }

    Box(modifier) {
        SpatialView(
            modifier = Modifier.pointerInput(Unit) {
                // One detector for every touch in the volume. It reads raw pointer samples and lets Grab decide
                // between a tap and a drag, so a head can be tapped or pulled and neither gesture hides the other.
                detectSpatialPointerEvent(context, TargetEntity.any()) { pointers ->
                    val p = pointers.firstOrNull() ?: return@detectSpatialPointerEvent false
                    scene.handSeen() // any sample means the hand is still there, even if it is holding still
                    pressedAt[0] = if (p.pressed && !p.isUpEvent()) SystemClock.uptimeMillis() else 0L
                    when (val event = grab.sample(p.targetedEntity?.getName(), p.x, p.y, p.pressed && !p.isUpEvent())) {
                        is Grab.Event.Tap -> tapped(event.target, scene)
                        is Grab.Event.Drag -> when {
                            event.target == PANEL_NAME -> scene.turnBy(event.dx)
                            event.target.startsWith(HEAD_PREFIX) -> headOf(event.target)?.let { (l, h) -> scene.pull(l, h, event.totalX, event.totalY) }
                        }
                        is Grab.Event.Release -> scene.letGo()?.let { (l, h) -> LabStore.dispatch(LabAction.ToggleHead(l, h)) }
                        null -> {}
                    }
                    true
                }
            },
            initial = { content, attachments ->
                scene.build()
                content.addEntity(scene.root)
                for (p in 0 until Config.SEQ) {
                    // Below the sphere: signal dots leave upward, so a label underneath is never covered by them.
                    attachments.entity("token$p")?.let { scene.label(it, BrainLayout.token(p), Vec3(0f, -BrainLayout.TOKEN_RADIUS * 2.9f, 0f)) }
                }
                for (s in 0 until Config.N_DIGITS) {
                    attachments.entity("out$s")?.let { scene.label(it, BrainLayout.output(s), Vec3(0f, BrainLayout.OUTPUT_RADIUS * 2.4f, 0f)) }
                }
                attachments.entity("legend")?.let { scene.attachAt(it, BrainLayout.legend) }
                attachments.entity("test")?.let { scene.attachLabel(it, BrainLayout.test, BrainLayout.CONTROL_RADIUS) }
                attachments.entity("shuffle")?.let { scene.attachLabel(it, BrainLayout.shuffle, BrainLayout.CONTROL_RADIUS) }
                attachments.entity("restore")?.let { scene.attachLabel(it, BrainLayout.restore, BrainLayout.CONTROL_RADIUS) }
                attachments.entity("back")?.let { scene.attachLabel(it, BrainLayout.back, BrainLayout.CONTROL_RADIUS) }
                for (l in 0 until Config.N_LAYERS) for (h in 0 until Config.N_HEADS) {
                    attachments.entity("head$l$h")?.let { scene.headLabel(it, l, h) }
                }
                attachments.entity("header")?.let { scene.attachAt(it, BrainLayout.header) }
                attachments.entity("shelf")?.let { scene.attachAt(it, BrainLayout.shelfCaption) }
                state?.let { scene.frame(it, 0f) }
            },
            update = { _, _ -> },
            attachments = {
                for (p in 0 until Config.SEQ) {
                    AttachmentPanel(id = "token$p") {
                        val st = LabStore.state
                        // Digits the model has not reached yet for the answer in focus are shown faintly.
                        val reached = st != null && p <= st.run.queryPosition(st.focusSlot)
                        Label(st?.run?.inputTokens?.getOrNull(p)?.let(::tokenLabel) ?: "", if (reached) Palette.ink else Palette.ink.copy(alpha = 0.3f))
                    }
                }
                for (s in 0 until Config.N_DIGITS) {
                    AttachmentPanel(id = "out$s") {
                        val slot = LabStore.state?.run?.slots?.getOrNull(s)
                        Label(slot?.predicted?.let(::tokenLabel) ?: "", if (slot?.correct == false) Palette.wrong else Palette.correct)
                    }
                }
                AttachmentPanel(id = "header") {
                    val st = LabStore.state
                    val offline = remember { evidence(context) }
                    val run = st?.run
                    Column(horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(10.dp)) {
                        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(18.dp)) {
                            Text("Inside the model", fontSize = 44.sp, fontWeight = FontWeight(700), color = Palette.guide)
                            if (run != null) {
                                Text(
                                    "Its answer: " + run.slots.joinToString(" ") { tokenLabel(it.predicted) } +
                                        if (run.allCorrect) "  sorted correctly" else "  ${run.correctCount} of ${Config.N_DIGITS} correct",
                                    fontSize = 44.sp, fontWeight = FontWeight(700), color = if (run.allCorrect) Palette.correct else Palette.wrong,
                                )
                            }
                        }
                        if (st != null) {
                            // The guide lives inside the volume too, so the whole experiment can be done from here.
                            val check = LabStore.spotCheck?.takeIf { it.mask == st.mask }
                            val measured = when {
                                LabStore.testFailed -> "The test could not run on this device. "
                                // beside the offline measurement for the same heads, so the two can be compared here too
                                check != null -> "Tested on this device: ${check.sorted} of ${check.inputs} sorted" +
                                    (offline?.subsetAccuracy?.getOrNull(st.mask.code)?.let { " (offline, ${String.format(java.util.Locale.US, "%,d", offline.subsetSample)} inputs: ${pct(it)}). " } ?: ". ")
                                else -> ""
                            }
                            // The strip turns green once both challenges are met.
                            val done = LabStore.guide.step == GuideStep.DONE
                            Box(Modifier.widthIn(max = 1300.dp).clip(RoundedCornerShape(16.dp)).background(if (done) Palette.correct else Palette.guide).padding(horizontal = 18.dp, vertical = 8.dp)) {
                                Text(measured + GuideText.line(LabStore.guide, Place.VOLUME, st, LabStore.testedShare(st.mask)), fontSize = 30.sp, fontWeight = FontWeight(600), color = Palette.dark)
                            }
                        }
                    }
                }
                AttachmentPanel(id = "legend") {
                    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                        LegendLine(Palette.correct, "Front: digits it reads. Back: digits it writes; tap one")
                        LegendLine(Palette.head(0, 0), "Middle: attention heads. Pull one out, or tap it")
                        LegendLine(Palette.head(0, 3), "% on a head: accuracy lost if that head alone is removed (offline)")
                        LegendLine(Palette.ink, "White lines: up to 4 strongest links, layer 1 to layer 2")
                        LegendLine(Palette.guide, "Drag the panel to turn it")
                    }
                }
                AttachmentPanel(id = "shelf") {
                    val out = LabStore.state?.mask?.let { HEADS - it.activeCount } ?: 0
                    Text(if (out == 0) "" else "Taken out", fontSize = 26.sp, fontWeight = FontWeight(700), color = Palette.ink)
                }
                AttachmentPanel(id = "test") { ControlLabel(if (LabStore.testing) "Testing" else "Test 500") { control(TEST_NAME) } }
                AttachmentPanel(id = "shuffle") { ControlLabel("Shuffle") { control(SHUFFLE_NAME) } }
                AttachmentPanel(id = "restore") { ControlLabel("Restore") { control(RESTORE_NAME) } }
                AttachmentPanel(id = "back") { ControlLabel("Back") { control(BACK_NAME) } }
                for (l in 0 until Config.N_LAYERS) for (h in 0 until Config.N_HEADS) {
                    AttachmentPanel(id = "head$l$h") {
                        val st = LabStore.state
                        val on = st?.mask?.get(l, h) != false
                        // Beside the name: on how many inputs in a hundred this head's strongest look is on the digit
                        // being written, for the answer in focus (measured offline). Tap another answer and it changes.
                        val finds = "  \u2212${HeadCosts.lost(l, h)}%"
                        // The name is a button too, so a head can be taken out by its orb or by its name.
                        Text(
                            "L${l + 1} head ${h + 1}" + if (on) finds else " off",
                            fontSize = 26.sp, fontWeight = FontWeight(700), color = if (on) Palette.head(l, h) else Palette.ink,
                            modifier = Modifier.clip(RoundedCornerShape(10.dp)).background(Palette.dark.copy(alpha = 0.82f))
                                .clickable { LabStore.dispatch(LabAction.ToggleHead(l, h)) }.padding(horizontal = 8.dp, vertical = 2.dp),
                        )
                    }
                }
            },
        )
    }
}

/** What a tap on the entity called [name] does. */
private fun tapped(name: String, scene: BrainScene) {
    when {
        name == PANEL_NAME -> scene.faceFront()
        name == BACK_NAME || name == TEST_NAME || name == SHUFFLE_NAME || name == RESTORE_NAME -> control(name)
        name.startsWith(OUT_PREFIX) -> name.removePrefix(OUT_PREFIX).toIntOrNull()?.let { LabStore.dispatch(LabAction.Focus(it)) }
        name.startsWith(HEAD_PREFIX) -> headOf(name)?.let { (l, h) -> LabStore.dispatch(LabAction.ToggleHead(l, h)) }
    }
}

private var lastControl = ""
private var lastControlAt = 0L

/**
 * Runs one of the four controls. A control can be reached through its orb or through its name, and one
 * touch can arrive by both routes, so the same control is ignored for a moment after it has fired.
 */
private fun control(name: String) {
    val now = SystemClock.uptimeMillis()
    if (name == lastControl && now - lastControlAt < 400) return
    lastControl = name
    lastControlAt = now
    when (name) {
        BACK_NAME -> LabStore.leaveModel()
        TEST_NAME -> LabStore.runSpotCheck()
        SHUFFLE_NAME -> LabStore.dispatch(LabAction.Shuffle(System.nanoTime()))
        RESTORE_NAME -> LabStore.dispatch(LabAction.RestoreHeads)
    }
}

/** Which head an entity name such as "head:1:2" refers to. */
private fun headOf(name: String): Pair<Int, Int>? {
    val parts = name.removePrefix(HEAD_PREFIX).split(":")
    val layer = parts.getOrNull(0)?.toIntOrNull() ?: return null
    val head = parts.getOrNull(1)?.toIntOrNull() ?: return null
    return if (layer in 0 until Config.N_LAYERS && head in 0 until Config.N_HEADS) layer to head else null
}

/** The name above a control orb. It is also a button, so either the name or the orb can be tapped. */
@Composable
private fun ControlLabel(text: String, onClick: () -> Unit) {
    Box(
        Modifier.clip(RoundedCornerShape(22.dp)).background(Palette.guide).clickable(onClick = onClick)
            .padding(horizontal = 18.dp, vertical = 8.dp),
    ) {
        Text(text, fontSize = 30.sp, fontWeight = FontWeight(700), color = Palette.dark)
    }
}

/** One legend entry: a colour dot matching what it describes, then the words. */
@Composable
private fun LegendLine(dot: Color, text: String) {
    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(14.dp)) {
        Box(Modifier.size(22.dp).clip(CircleShape).background(dot))
        Text(text, fontSize = 24.sp, fontWeight = FontWeight(600), color = Palette.ink)
    }
}

@Composable
private fun Label(text: String, color: Color) {
    Text(text, fontSize = 44.sp, fontWeight = FontWeight(700), color = color)
}

/** A drawable thing whose visibility we track, so showing or hiding it twice in a row costs one engine call. */
private class Part(val entity: Entity, val material: UnlitMaterial) {
    private var shown = true
    fun show(on: Boolean) { if (on != shown) { entity.enabled = on; shown = on } }
}

/** Owns every entity in the volume. Built once; [frame] moves, recolours, shows and hides. */
internal class BrainScene {
    val root = Entity()

    /** Everything that turns with the model: digits, answers, beams and signal dots. Heads and labels follow it. */
    private val stage = Entity()

    /** The dark backdrop. Dragging it turns the model. Set by [build]. */
    private lateinit var panel: Entity
    private var built = false
    private val turning = ArrayList<Triple<Entity, Vec3, Vec3>>() // label, the point it names, its offset from that point
    private val headLabels = arrayOfNulls<Entity>(HEADS)

    // Pulling: the head in the viewer's hand, and each head's displacement from where it rests.
    private var held = -1
    private var heldAt = 0f
    private val pulled = Array(HEADS) { Vec3(0f, 0f, 0f) }

    // Turning: where the drag asks the model to be, and where it is drawn this frame.
    private var dragX = 0f
    private var yaw = 0f
    private var posed = false
    private val tokens = ArrayList<Part>()
    private val outputs = ArrayList<Part>()
    private val heads = ArrayList<Part>()
    private val readBeams = ArrayList<Part>() // [HEADS * SEQ]
    private val writeBeams = ArrayList<Part>() // [HEADS]
    private val readPulses = ArrayList<Part>() // [HEADS * SEQ]
    private val writePulses = ArrayList<Part>() // [HEADS]
    private val feedBeams = ArrayList<Part>() // [N_HEADS * N_HEADS]: layer-1 head a to layer-2 head b

    // Animation state.
    private val level = FloatArray(HEADS) { 1f } // 1 = head fully present, 0 = fully removed
    private val flashAt = FloatArray(Config.N_DIGITS) { Float.NEGATIVE_INFINITY }
    private var lastState: LabState? = null
    private var lastTime = 0f
    private var settled = false

    fun build() {
        if (built) return
        built = true
        val tokenMesh = MeshResource.createSphere(BrainLayout.TOKEN_RADIUS)
        val outputMesh = MeshResource.createSphere(BrainLayout.OUTPUT_RADIUS)
        val headMesh = MeshResource.createSphere(BrainLayout.HEAD_RADIUS)
        val pulseMesh = MeshResource.createSphere(BeamStyle.PULSE_RADIUS)
        val beamMesh = MeshResource.createCylinder(1f, 1f) // unit cylinder, sized per beam by scale

        root.transform().setScaleVector(Vector3(BrainLayout.SCENE_SCALE, BrainLayout.SCENE_SCALE, BrainLayout.SCENE_SCALE))
        root.addChild(stage)
        // A dark, slightly see-through panel behind the scene, so the room stays in view. It can be dragged to turn the model; every orb is in front of it.
        val sheet = UnlitMaterial.create(BlendingMode.TRANSPARENT).apply { setBaseColor(Palette.dark.toColor4()); setOpacity(BACKDROP_OPACITY) }
        panel = ModelEntity(MeshResource.createBox(Vector3(BrainLayout.BACKDROP_WIDTH, BrainLayout.BACKDROP_HEIGHT, 0.02f), 0.008f), sheet)
        panel.place(BrainLayout.backdrop)
        panel.setName(PANEL_NAME)
        panel.components.set(InteractableComponent())
        panel.components.set(
            CollisionComponent(
                collisionShape = listOf(ShapeResource.createBox(Vector3(BrainLayout.BACKDROP_WIDTH, BrainLayout.BACKDROP_HEIGHT, 0.02f))),
                physicsMaterial = PhysicsMaterialResource(),
            )
        )
        root.addChild(panel)
        // Controls inside the volume, so the 3D view works on its own. Same places every time.
        val controlMesh = MeshResource.createSphere(BrainLayout.CONTROL_RADIUS)
        // A control answers a tap on its orb or on the name above it, so its touch area is a box covering both.
        val controlReach = ShapeResource.createBox(Vector3(0.13f, 0.24f, 0.07f))
        part(controlMesh, Palette.pulse, BrainLayout.test).entity.tappable(TEST_NAME, controlReach)
        part(controlMesh, Palette.control, BrainLayout.shuffle).entity.tappable(SHUFFLE_NAME, controlReach)
        part(controlMesh, Palette.correct, BrainLayout.restore).entity.tappable(RESTORE_NAME, controlReach)
        part(controlMesh, Palette.guide, BrainLayout.back).entity.tappable(BACK_NAME, controlReach)
        for (p in 0 until Config.SEQ) tokens += part(tokenMesh, Palette.dim, BrainLayout.token(p), stage).also { it.entity.shine(BrainLayout.TOKEN_RADIUS) }
        for (s in 0 until Config.N_DIGITS) {
            // Tap an answer to see how the model wrote that one.
            outputs += part(outputMesh, Palette.correct, BrainLayout.output(s), stage).also { it.entity.tappable("$OUT_PREFIX$s", BrainLayout.OUTPUT_RADIUS * 1.3f); it.entity.shine(BrainLayout.OUTPUT_RADIUS) }
        }
        repeat(Config.N_HEADS * Config.N_HEADS) { feedBeams += part(beamMesh, Palette.ink, parent = stage).also { it.show(false) } }
        for (l in 0 until Config.N_LAYERS) for (h in 0 until Config.N_HEADS) {
            val head = part(headMesh, Palette.head(l, h), BrainLayout.head(l, h))
            head.entity.tappable("$HEAD_PREFIX$l:$h", BrainLayout.HEAD_RADIUS * 1.4f)
            head.entity.shine(BrainLayout.HEAD_RADIUS)
            heads += head
            repeat(Config.SEQ) {
                readBeams += part(beamMesh, Palette.head(l, h), parent = stage).also { it.show(false) }
                readPulses += part(pulseMesh, Palette.pulse, parent = stage).also { it.show(false) }
            }
            writeBeams += part(beamMesh, Palette.head(l, h), parent = stage).also { it.show(false) }
            writePulses += part(pulseMesh, Palette.pulse, parent = stage).also { it.show(false) }
        }
    }

    /**
     * Gives a ball a soft highlight, up and to the left on the side facing the viewer, so it reads as a
     * solid ball and not a flat disc. The materials here are unlit, so the highlight is a small pale
     * ball set just under the surface; it rides with its parent wherever that goes.
     */
    private fun Entity.shine(radius: Float) {
        val glint = UnlitMaterial.create(BlendingMode.TRANSPARENT).apply { setBaseColor(Color.White.toColor4()); setOpacity(SHINE_OPACITY) }
        val spot = ModelEntity(MeshResource.createSphere(radius * 0.46f), glint)
        spot.place(Vec3(-radius * 0.30f, radius * 0.34f, radius * 0.42f))
        addChild(spot)
    }

    /** Makes an entity respond to taps under [name], and highlight when the viewer points at it. */
    private fun Entity.tappable(name: String, reach: Float) = tappable(name, ShapeResource.createSphere(reach))

    private fun Entity.tappable(name: String, reach: ShapeResource) {
        setName(name)
        components.set(InteractableComponent())
        components.set(CollisionComponent(collisionShape = listOf(reach), physicsMaterial = PhysicsMaterialResource()))
        components.set(HoverEffectComponent())
    }

    fun attachLabel(label: Entity, at: Vec3, radius: Float) = attachAt(label, Vec3(at.x, at.y + radius * 2.4f, at.z))

    /** A label that names a point of the model. It follows the point as the model turns, and always faces front. */
    fun label(entity: Entity, point: Vec3, offset: Vec3) {
        turning += Triple(entity, point, offset)
        attachAt(entity, point + offset)
    }

    fun headLabel(entity: Entity, layer: Int, head: Int) {
        headLabels[layer * Config.N_HEADS + head] = entity
        attachAt(entity, BrainLayout.head(layer, head) + HEAD_LABEL_IN)
    }

    /** The viewer dragged sideways by [dx] since the last report. */
    fun turnBy(dx: Float) {
        // Kept within the turning limits, so reversing the drag reverses the turn at once.
        val maxX = Turning.MAX_YAW_DEGREES / Turning.DEGREES_PER_UNIT
        dragX = (dragX + dx).coerceIn(-maxX, maxX)
    }

    /** The viewer is dragging head ([layer], [head]) and has moved ([totalX], [totalY]) since pressing; it follows the hand. */
    fun pull(layer: Int, head: Int, totalX: Float, totalY: Float) {
        val i = layer * Config.N_HEADS + head
        held = i
        heldAt = lastTime
        pulled[i] = Pulling.offset(totalX, totalY)
    }

    /** The hand reported something, so it has not left. */
    fun handSeen() { heldAt = lastTime }

    /** True when a head is still marked as held but the hand has reported nothing at all for a long while. */
    fun abandoned(): Boolean = held >= 0 && lastTime - heldAt > 3f

    /** The viewer let go. Returns the head to move in or out of the model, if it was pulled far enough. */
    fun letGo(): Pair<Int, Int>? {
        val i = held
        held = -1
        if (i < 0) return null
        return if (Pulling.changesPlaces(pulled[i])) (i / Config.N_HEADS) to (i % Config.N_HEADS) else null
    }

    /** Turns the model back to face the front. */
    fun faceFront() { dragX = 0f }

    fun attachAt(entity: Entity, at: Vec3) {
        entity.place(at)
        root.addChild(entity)
    }

    /** Advance every animation to [time] seconds and draw [s]. Safe to call every frame. */
    fun frame(s: LabState, time: Float) {
        if (!built) return
        val dt = (time - lastTime).coerceIn(0f, 0.1f)
        lastTime = time

        val previous = lastState
        val changed = previous !== s
        if (changed) {
            if (previous != null) {
                for (i in 0 until Config.N_DIGITS) {
                    if (previous.run.slots[i].predicted != s.run.slots[i].predicted) flashAt[i] = time
                }
            }
            lastState = s
        }

        var moving = false
        for (l in 0 until Config.N_LAYERS) for (h in 0 until Config.N_HEADS) {
            val i = l * Config.N_HEADS + h
            val target = if (s.mask[l, h]) 1f else 0f
            if (abs(level[i] - target) > 0.004f) { level[i] = Motion.approach(level[i], target, dt); moving = true } else level[i] = target
            // A head that has been let go glides from where the hand left it to where it now belongs.
            if (i != held && pulled[i].length > 0f) {
                pulled[i] = if (pulled[i].length < 0.002f) Vec3(0f, 0f, 0f) else pulled[i] * (1f - Motion.approach(0f, 1f, dt))
                moving = true
            }
            if (i == held) moving = true
        }

        // Turning: follow the drag, smoothly.
        // A slow sway of a few degrees while nobody is turning it, so the depth shows without any input.
        val sway = if (dragX == 0f) SWAY_DEGREES * kotlin.math.sin(time * SWAY_RATE) else 0f
        val wantYaw = (Turning.yaw(dragX) + sway).coerceIn(-Turning.MAX_YAW_DEGREES, Turning.MAX_YAW_DEGREES)
        val turned = !posed || abs(yaw - wantYaw) > 0.02f
        if (turned) {
            val pace = 0.08f
            yaw = if (abs(yaw - wantYaw) > 0.02f) Motion.approach(yaw, wantYaw, dt, pace) else wantYaw
            pose()
            posed = true
        }

        if (changed || moving || !settled) {
            drawStatic(s)
            settled = !moving
        } else if (turned) {
            placeHeads() // beams and digits turn with the stage; only the heads and labels are placed by hand
        }
        drawPulses(s, time)
        for (i in 0 until Config.N_DIGITS) {
            val k = Motion.flashScale(time - flashAt[i])
            outputs[i].entity.transform().setScaleVector(Vector3(k, k, k))
        }
    }

    /** Turns the stage and moves the labels that follow it. Heads are placed in [placeHeads]. */
    private fun pose() {
        val q = Turning.rotation(yaw)
        stage.transform().setQuaternion(Quat(q.x, q.y, q.z, q.w))
        for ((entity, point, offset) in turning) entity.place(Turning.placed(point, yaw) + offset)
    }

    /** What a read beam shows: the head's attention weight, fading out while the head is being removed. */
    private fun readWeight(s: LabState, l: Int, h: Int, query: Int, src: Int): Float =
        if (src <= query) s.run.trace.attention(l, h, query, src) * level[l * Config.N_HEADS + h] * attached(l * Config.N_HEADS + h) else 0f

    /** 1 while a head sits where it belongs, falling to 0 as it is pulled away, so its beams let go of it. */
    private fun attached(i: Int): Float = (1f - pulled[i].length / Pulling.RELEASE_DISTANCE).coerceIn(0f, 1f)

    /**
     * What a beam from a head to the answer shows: how much removing that head would change this
     * answer, relative to the head that matters most for it. Measured, not inferred from attention.
     */
    private fun writeWeight(s: LabState, l: Int, h: Int): Float =
        s.influence.relative(s.focusSlot, l, h) * level[l * Config.N_HEADS + h] * attached(l * Config.N_HEADS + h)

    /**
     * What a line between the layers shows: how much the layer-2 head's output changes when that
     * layer-1 head is removed, for the answer in focus.
     */
    private fun feedWeight(s: LabState, from: Int, to: Int): Float =
        s.influence.feed(s.focusSlot, from, to) * level[from] * level[Config.N_HEADS + to] * attached(from) * attached(Config.N_HEADS + to)

    private fun drawStatic(s: LabState) {
        placeHeads()
        // Only the strongest few links are drawn, so they can be read; every layer-1 head feeds every layer-2 head a little.
        val feeds = FloatArray(Config.N_HEADS * Config.N_HEADS) { feedWeight(s, it / Config.N_HEADS, it % Config.N_HEADS) }
        val shown = feeds.indices.sortedByDescending { feeds[it] }.take(FEED_SHOWN).filter { feeds[it] >= FEED_MIN }.toSet() // exactly four at most, ties by index
        for (a in 0 until Config.N_HEADS) for (b in 0 until Config.N_HEADS) {
            val i = a * Config.N_HEADS + b
            feedBeams[i].span(BrainLayout.head(0, a), BrainLayout.head(1, b), if (i in shown) feeds[i] * FEED_WIDTH else 0f)
        }
        val query = s.run.queryPosition(s.focusSlot)
        for (p in 0 until Config.SEQ) {
            tokens[p].material.setBaseColor((if (p == query) Palette.guide else Palette.ink).toColor4())
            tokens[p].material.setOpacity(if (p <= query) 1f else 0.2f)
        }
        s.run.slots.forEachIndexed { i, slot ->
            outputs[i].material.setBaseColor((if (slot.correct) Palette.correct else Palette.wrong).toColor4())
            outputs[i].material.setOpacity(if (i == s.focusSlot) 1f else 0.4f)
        }
        for (l in 0 until Config.N_LAYERS) for (h in 0 until Config.N_HEADS) {
            val i = l * Config.N_HEADS + h
            val k = level[i]
            heads[i].material.setBaseColor(lerp(lerp(Palette.off, Palette.head(l, h), 0.35f), Palette.head(l, h), k).toColor4())
            heads[i].material.setOpacity(0.85f + 0.15f * k) // a removed head stays clearly visible, in a muted version of its colour
            val size = 0.75f + 0.25f * k
            heads[i].entity.transform().setScaleVector(Vector3(size, size, size))
            val headAt = BrainLayout.head(l, h)
            for (src in 0 until Config.SEQ) {
                readBeams[i * Config.SEQ + src].span(BrainLayout.token(src), headAt, readWeight(s, l, h, query, src))
            }
            writeBeams[i].span(headAt, BrainLayout.output(s.focusSlot), writeWeight(s, l, h))
        }
    }

    /** A head that is taken out leaves the model: it glides to its place on the shelf, and back when restored. */
    private fun placeHeads() {
        for (l in 0 until Config.N_LAYERS) for (h in 0 until Config.N_HEADS) {
            val i = l * Config.N_HEADS + h
            val k = level[i]
            val inModel = Turning.placed(BrainLayout.head(l, h), yaw)
            val shelf = BrainLayout.shelf(l, h)
            heads[i].entity.place(Pulling.within((if (k >= 1f) inModel else Motion.lerp(shelf, inModel, k)) + pulled[i]))
            headLabels[i]?.place(Motion.lerp(shelf + HEAD_LABEL_OUT, inModel + HEAD_LABEL_IN, k) + pulled[i])
        }
    }

    private fun drawPulses(s: LabState, time: Float) {
        val query = s.run.queryPosition(s.focusSlot)
        val out = BrainLayout.output(s.focusSlot)
        for (l in 0 until Config.N_LAYERS) for (h in 0 until Config.N_HEADS) {
            val i = l * Config.N_HEADS + h
            val phase = Motion.phase(time, i, HEADS) // staggered so the dots are easy to follow; the timing carries no meaning
            val read = Motion.readPulse(phase)
            val write = Motion.writePulse(phase)
            val headAt = BrainLayout.head(l, h)
            for (src in 0 until Config.SEQ) {
                val pulse = readPulses[i * Config.SEQ + src]
                val on = read >= 0f && readWeight(s, l, h, query, src) >= BeamStyle.PULSE_MIN_WEIGHT
                pulse.show(on)
                if (on) pulse.entity.place(Motion.lerp(BrainLayout.token(src), headAt, read))
            }
            val on = write >= 0f && writeWeight(s, l, h) >= BeamStyle.PULSE_MIN_WEIGHT
            writePulses[i].show(on)
            if (on) writePulses[i].entity.place(Motion.lerp(headAt, out, write))
        }
    }

    fun dispose() {
        if (!built) return
        root.removeFromParent()
        root.destroy()
        built = false
    }

    private fun part(mesh: MeshResource, color: Color, at: Vec3? = null, parent: Entity = root): Part {
        val material = UnlitMaterial.create(BlendingMode.TRANSPARENT).apply { setBaseColor(color.toColor4()) }
        val entity = ModelEntity(mesh, material)
        if (at != null) entity.place(at)
        parent.addChild(entity)
        return Part(entity, material)
    }

    private fun Part.span(from: Vec3, to: Vec3, weight: Float) {
        if (!BeamStyle.visible(weight)) { show(false); return }
        val pose = Beams.between(from, to)
        val r = BeamStyle.radius(weight)
        entity.transform().apply {
            setPosition(pose.center.v())
            setQuaternion(Quat(pose.rotation.x, pose.rotation.y, pose.rotation.z, pose.rotation.w))
            setScaleVector(Vector3(r, pose.length, r))
        }
        material.setOpacity(BeamStyle.opacity(weight))
        show(true)
    }

    private fun Entity.transform(): TransformComponent =
        components[TransformComponent::class.java] ?: TransformComponent().also { components.set(it) }

    private fun Entity.place(at: Vec3) = transform().setPosition(at.v())
    private fun Vec3.v() = Vector3(x, y, z)
    private fun Color.toColor4() = Color4(red, green, blue, alpha)
}
