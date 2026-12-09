package dev.headroom.app.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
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
import com.pico.spatial.ui.foundation.gesture.detectSpatialTapGesture
import dev.headroom.app.LabStore
import dev.headroom.core.BeamStyle
import dev.headroom.core.Beams
import dev.headroom.core.BrainLayout
import dev.headroom.core.Config
import dev.headroom.core.LabAction
import dev.headroom.core.LabState
import dev.headroom.core.Motion
import dev.headroom.core.Vec3
import kotlin.coroutines.cancellation.CancellationException
import kotlin.math.abs
import kotlinx.coroutines.delay

private const val HEAD_PREFIX = "head:"
private const val BACK_NAME = "back"
private const val HEADS = Config.N_LAYERS * Config.N_HEADS

/**
 * The model as a volume with real depth. Front and low: the 12 digits the model reads. Behind them:
 * layer 1's four attention heads, then layer 2's, each further back and higher. Top and back: the six
 * digits it writes. For the answer in focus, a beam from a digit to a head is that head's attention
 * weight, drawn linearly. Pulses of light travel digit to head to answer along the strong beams.
 * Tap (pinch) a head to remove it: its light drains away and the model runs again without it.
 */
@Composable
fun ModelVolume(modifier: Modifier = Modifier) {
    val state = LabStore.state
    val context = LocalContext.current
    val scene = remember { BrainScene() }
    DisposableEffect(Unit) {
        LabStore.onModelShown(true)
        onDispose {
            scene.dispose()
            LabStore.onModelShown(false)
        }
    }

    // One frame loop drives every animation. It reads the store directly, so it never recomposes the UI.
    LaunchedEffect(scene) {
        fun draw(seconds: Float) { LabStore.state?.let { scene.frame(it, seconds) } }
        try {
            val start = withFrameNanos { it }
            while (true) withFrameNanos { now -> draw((now - start) / 1e9f) }
        } catch (e: CancellationException) {
            throw e
        } catch (e: IllegalStateException) {
            // No frame clock in this container: fall back to a plain 60 Hz timer.
            val start = System.nanoTime()
            while (true) { delay(16); draw((System.nanoTime() - start) / 1e9f) }
        }
    }

    Box(modifier) {
        SpatialView(
            modifier = Modifier.pointerInput(Unit) {
                detectSpatialTapGesture(context, TargetEntity.any()) { tap ->
                    val name = tap.targetEntity?.getName()
                    if (name == BACK_NAME) { LabStore.leaveModel(); return@detectSpatialTapGesture }
                    val parts = name?.removePrefix(HEAD_PREFIX)?.split(":")
                    val layer = parts?.getOrNull(0)?.toIntOrNull()
                    val head = parts?.getOrNull(1)?.toIntOrNull()
                    if (layer != null && head != null) LabStore.dispatch(LabAction.ToggleHead(layer, head))
                }
            },
            initial = { content, attachments ->
                scene.build()
                content.addEntity(scene.root)
                for (p in 0 until Config.SEQ) {
                    // Below the sphere: signal dots leave upward, so a label underneath is never covered by them.
                    attachments.entity("token$p")?.let { scene.attachLabel(it, BrainLayout.token(p), -BrainLayout.TOKEN_RADIUS) }
                }
                for (s in 0 until Config.N_DIGITS) {
                    attachments.entity("out$s")?.let { scene.attachLabel(it, BrainLayout.output(s), BrainLayout.OUTPUT_RADIUS) }
                }
                attachments.entity("legend")?.let { scene.attachAt(it, BrainLayout.legend) }
                attachments.entity("back")?.let { scene.attachAt(it, BrainLayout.backLabel) }
                attachments.entity("header")?.let { scene.attachAt(it, BrainLayout.header) }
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
                    val run = LabStore.state?.run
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
                }
                AttachmentPanel(id = "legend") {
                    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                        LegendLine(Palette.ink, "Bottom row: the digits it reads")
                        LegendLine(Palette.heads[0], "Coloured orbs: attention heads. Tap one to remove it")
                        LegendLine(Palette.correct, "Top row: the digits it writes")
                    }
                }
                AttachmentPanel(id = "back") {
                    Box(
                        Modifier.clip(RoundedCornerShape(28.dp)).background(Palette.guide)
                            .clickable { LabStore.leaveModel() }
                            .padding(horizontal = 34.dp, vertical = 14.dp),
                    ) {
                        Text("Back", fontSize = 44.sp, fontWeight = FontWeight(700), color = Palette.dark)
                    }
                }
            },
        )
    }
}

/** One legend entry: a colour dot matching what it describes, then the words. */
@Composable
private fun LegendLine(dot: Color, text: String) {
    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(14.dp)) {
        Box(Modifier.size(22.dp).clip(CircleShape).background(dot))
        Text(text, fontSize = 38.sp, fontWeight = FontWeight(600), color = Palette.ink)
    }
}

@Composable
private fun Label(text: String, color: Color) {
    Text(text, fontSize = 44.sp, fontWeight = FontWeight(700), color = color)
}

/** A drawable thing whose visibility we track, so an unchanged frame costs no engine calls. */
private class Part(val entity: Entity, val material: UnlitMaterial) {
    private var shown = true
    fun show(on: Boolean) { if (on != shown) { entity.enabled = on; shown = on } }
}

/** Owns every entity in the volume. Built once; [frame] moves, recolours, shows and hides. */
private class BrainScene {
    val root = Entity()
    private var built = false
    private val tokens = ArrayList<Part>()
    private val outputs = ArrayList<Part>()
    private val heads = ArrayList<Part>()
    private val readBeams = ArrayList<Part>() // [HEADS * SEQ]
    private val writeBeams = ArrayList<Part>() // [HEADS]
    private val readPulses = ArrayList<Part>() // [HEADS * SEQ]
    private val writePulses = ArrayList<Part>() // [HEADS]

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
        // A solid dark panel behind the scene. It has no collider, so taps pass through to the orbs.
        val sheet = UnlitMaterial.create(BlendingMode.OPAQUE).apply { setBaseColor(Palette.dark.toColor4()) }
        val panel = ModelEntity(MeshResource.createBox(Vector3(BrainLayout.BACKDROP_WIDTH, BrainLayout.BACKDROP_HEIGHT, 0.02f), 0.008f), sheet)
        panel.place(BrainLayout.backdrop)
        root.addChild(panel)
        // The way out: a yellow orb the viewer can tap, in the same place every time.
        part(MeshResource.createSphere(BrainLayout.BACK_RADIUS), Palette.guide, BrainLayout.back).entity.apply {
            setName(BACK_NAME)
            components.set(InteractableComponent())
            components.set(
                CollisionComponent(
                    collisionShape = listOf(ShapeResource.createSphere(BrainLayout.BACK_RADIUS * 1.5f)),
                    physicsMaterial = PhysicsMaterialResource(),
                )
            )
        }
        for (p in 0 until Config.SEQ) tokens += part(tokenMesh, Palette.dim, BrainLayout.token(p))
        for (s in 0 until Config.N_DIGITS) outputs += part(outputMesh, Palette.correct, BrainLayout.output(s))
        for (l in 0 until Config.N_LAYERS) for (h in 0 until Config.N_HEADS) {
            val head = part(headMesh, Palette.heads[h], BrainLayout.head(l, h))
            head.entity.setName("$HEAD_PREFIX$l:$h")
            head.entity.components.set(InteractableComponent())
            head.entity.components.set(
                CollisionComponent(
                    collisionShape = listOf(ShapeResource.createSphere(BrainLayout.HEAD_RADIUS * 1.4f)),
                    physicsMaterial = PhysicsMaterialResource(),
                )
            )
            heads += head
            repeat(Config.SEQ) {
                readBeams += part(beamMesh, Palette.heads[h]).also { it.show(false) }
                readPulses += part(pulseMesh, Palette.pulse).also { it.show(false) }
            }
            writeBeams += part(beamMesh, Palette.heads[h]).also { it.show(false) }
            writePulses += part(pulseMesh, Palette.pulse).also { it.show(false) }
        }
    }

    fun attachLabel(label: Entity, at: Vec3, radius: Float) = attachAt(label, Vec3(at.x, at.y + radius * 2.4f, at.z))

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
        }

        if (changed || moving || !settled) {
            drawStatic(s)
            settled = !moving
        }
        drawPulses(s, Motion.phase(time))
        for (i in 0 until Config.N_DIGITS) {
            val k = Motion.flashScale(time - flashAt[i])
            outputs[i].entity.transform().setScaleVector(Vector3(k, k, k))
        }
    }

    private fun strongest(s: LabState, query: Int): Float {
        var m = 1e-6f
        for (l in 0 until Config.N_LAYERS) for (h in 0 until Config.N_HEADS) m = maxOf(m, s.run.trace.headOutputNorm(l, h, query))
        return m
    }

    /** What a read beam shows: the head's attention weight, fading out while the head is being removed. */
    private fun readWeight(s: LabState, l: Int, h: Int, query: Int, src: Int): Float =
        if (src <= query) s.run.trace.attention(l, h, query, src) * level[l * Config.N_HEADS + h] else 0f

    /** How strongly a head wrote at the focused position, relative to the strongest head. */
    private fun writeWeight(s: LabState, l: Int, h: Int, query: Int, max: Float): Float =
        s.run.trace.headOutputNorm(l, h, query) / max * level[l * Config.N_HEADS + h]

    private fun drawStatic(s: LabState) {
        val query = s.run.queryPosition(s.focusSlot)
        for (p in 0 until Config.SEQ) {
            tokens[p].material.setBaseColor((if (p == query) Palette.guide else Palette.ink).toColor4())
            tokens[p].material.setOpacity(if (p <= query) 1f else 0.2f)
        }
        s.run.slots.forEachIndexed { i, slot ->
            outputs[i].material.setBaseColor((if (slot.correct) Palette.correct else Palette.wrong).toColor4())
            outputs[i].material.setOpacity(if (i == s.focusSlot) 1f else 0.4f)
        }
        val max = strongest(s, query)
        for (l in 0 until Config.N_LAYERS) for (h in 0 until Config.N_HEADS) {
            val i = l * Config.N_HEADS + h
            val k = level[i]
            heads[i].material.setBaseColor(lerp(Palette.off, Palette.heads[h], k).toColor4())
            heads[i].material.setOpacity(0.3f + 0.7f * k)
            val size = 0.75f + 0.25f * k
            heads[i].entity.transform().setScaleVector(Vector3(size, size, size))
            val headAt = BrainLayout.head(l, h)
            for (src in 0 until Config.SEQ) {
                readBeams[i * Config.SEQ + src].span(BrainLayout.token(src), headAt, readWeight(s, l, h, query, src))
            }
            writeBeams[i].span(headAt, BrainLayout.output(s.focusSlot), writeWeight(s, l, h, query, max))
        }
    }

    private fun drawPulses(s: LabState, phase: Float) {
        val query = s.run.queryPosition(s.focusSlot)
        val read = Motion.readPulse(phase)
        val write = Motion.writePulse(phase)
        val max = strongest(s, query)
        val out = BrainLayout.output(s.focusSlot)
        for (l in 0 until Config.N_LAYERS) for (h in 0 until Config.N_HEADS) {
            val i = l * Config.N_HEADS + h
            val headAt = BrainLayout.head(l, h)
            for (src in 0 until Config.SEQ) {
                val pulse = readPulses[i * Config.SEQ + src]
                val on = read >= 0f && readWeight(s, l, h, query, src) >= BeamStyle.PULSE_MIN_WEIGHT
                pulse.show(on)
                if (on) pulse.entity.place(Motion.lerp(BrainLayout.token(src), headAt, read))
            }
            val on = write >= 0f && writeWeight(s, l, h, query, max) >= BeamStyle.PULSE_MIN_WEIGHT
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

    private fun part(mesh: MeshResource, color: Color, at: Vec3? = null): Part {
        val material = UnlitMaterial.create(BlendingMode.TRANSPARENT).apply { setBaseColor(color.toColor4()) }
        val entity = ModelEntity(mesh, material)
        if (at != null) entity.place(at)
        root.addChild(entity)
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
