package dev.headroom.app.ui

import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.ui.Alignment
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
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
import dev.headroom.core.Vec3

private const val HEAD_PREFIX = "head:"

/**
 * The model as a volume you can walk around. Bottom arc: the 12 tokens the model reads. Middle: two
 * layers of four attention heads. Top arc: the six digits it writes. For the output slot in focus, a
 * beam from a token to a head is that head's attention weight on that token, drawn linearly.
 * Tap (pinch) a head to remove it from the model; tap again to put it back.
 */
@Composable
fun ModelVolume(modifier: Modifier = Modifier) {
    val state = LabStore.state
    val context = LocalContext.current
    val scene = remember { BrainScene() }
    DisposableEffect(Unit) { onDispose { scene.dispose() } }

    Box(modifier) {
        SpatialView(
            modifier = Modifier.pointerInput(Unit) {
                detectSpatialTapGesture(context, TargetEntity.any()) { tap ->
                    val parts = tap.targetEntity?.getName()?.removePrefix(HEAD_PREFIX)?.split(":")
                    val layer = parts?.getOrNull(0)?.toIntOrNull()
                    val head = parts?.getOrNull(1)?.toIntOrNull()
                    if (layer != null && head != null) LabStore.dispatch(LabAction.ToggleHead(layer, head))
                }
            },
            initial = { content, attachments ->
                scene.build()
                content.addEntity(scene.root)
                for (p in 0 until Config.SEQ) {
                    attachments.entity("token$p")?.let { scene.attachLabel(it, BrainLayout.token(p), BrainLayout.TOKEN_RADIUS) }
                }
                for (s in 0 until Config.N_DIGITS) {
                    attachments.entity("out$s")?.let { scene.attachLabel(it, BrainLayout.output(s), BrainLayout.OUTPUT_RADIUS) }
                }
                attachments.entity("legend")?.let { scene.attachAt(it, BrainLayout.legend) }
                state?.let(scene::render)
            },
            update = { _, _ -> state?.let(scene::render) },
            attachments = {
                for (p in 0 until Config.SEQ) {
                    AttachmentPanel(id = "token$p") {
                        Label(LabStore.state?.run?.inputTokens?.getOrNull(p)?.let(::tokenLabel) ?: "", Palette.ink)
                    }
                }
                for (s in 0 until Config.N_DIGITS) {
                    AttachmentPanel(id = "out$s") {
                        val slot = LabStore.state?.run?.slots?.getOrNull(s)
                        Label(slot?.predicted?.let(::tokenLabel) ?: "", if (slot?.correct == false) Palette.wrong else Palette.correct)
                    }
                }
                AttachmentPanel(id = "legend") {
                    Column(horizontalAlignment = Alignment.CenterHorizontally) {
                        Text("Bottom row: the digits it reads", fontSize = 20.sp, color = Palette.ink)
                        Text("Orbs: its eight attention heads. Tap one to remove it", fontSize = 20.sp, color = Palette.ink)
                        Text("Top row: the digits it writes", fontSize = 20.sp, color = Palette.ink)
                    }
                }
            },
        )
    }
}

@Composable
private fun Label(text: String, color: Color) {
    Text(text, fontSize = 44.sp, fontWeight = FontWeight(700), color = color)
}

/** Owns every entity in the volume. Built once; [render] only moves, recolours, shows and hides. */
private class BrainScene {
    val root = Entity()
    private var built = false
    private val tokenMats = ArrayList<UnlitMaterial>()
    private val headMats = ArrayList<UnlitMaterial>()
    private val outMats = ArrayList<UnlitMaterial>()
    private val readBeams = ArrayList<Pair<Entity, UnlitMaterial>>() // [L*H*SEQ]
    private val writeBeams = ArrayList<Pair<Entity, UnlitMaterial>>() // [L*H]

    fun build() {
        if (built) return
        built = true
        val tokenMesh = MeshResource.createSphere(BrainLayout.TOKEN_RADIUS)
        val headMesh = MeshResource.createSphere(BrainLayout.HEAD_RADIUS)
        val outputMesh = MeshResource.createSphere(BrainLayout.OUTPUT_RADIUS)
        val beamMesh = MeshResource.createCylinder(1f, 1f) // unit cylinder, sized per beam by scale

        for (p in 0 until Config.SEQ) tokenMats += orb(tokenMesh, BrainLayout.token(p), Palette.dim)
        for (s in 0 until Config.N_DIGITS) outMats += orb(outputMesh, BrainLayout.output(s), Palette.correct)
        for (l in 0 until Config.N_LAYERS) for (h in 0 until Config.N_HEADS) {
            val mat = material(Palette.heads[h], BlendingMode.TRANSPARENT)
            val e = ModelEntity(headMesh, mat)
            e.setName("$HEAD_PREFIX$l:$h")
            e.place(BrainLayout.head(l, h))
            e.components.set(InteractableComponent())
            e.components.set(
                CollisionComponent(
                    collisionShape = listOf(ShapeResource.createSphere(BrainLayout.HEAD_RADIUS * 1.4f)),
                    physicsMaterial = PhysicsMaterialResource(),
                )
            )
            root.addChild(e)
            headMats += mat
            repeat(Config.SEQ) { readBeams += beam(beamMesh, Palette.heads[h]) }
            writeBeams += beam(beamMesh, Palette.heads[h])
        }
    }

    fun attachLabel(label: Entity, at: Vec3, radius: Float) {
        label.place(Vec3(at.x, at.y + radius * 2.4f, at.z))
        root.addChild(label)
    }

    fun attachAt(entity: Entity, at: Vec3) {
        entity.place(at)
        root.addChild(entity)
    }

    fun render(s: LabState) {
        if (!built) return
        val trace = s.run.trace
        val query = s.run.queryPosition(s.focusSlot)
        for (p in 0 until Config.SEQ) {
            tokenMats[p].setBaseColor((if (p == query) Palette.ink else Palette.dim).toColor4())
            tokenMats[p].setOpacity(if (p <= query) 1f else 0.25f)
        }
        s.run.slots.forEachIndexed { i, slot ->
            outMats[i].setBaseColor((if (slot.correct) Palette.correct else Palette.wrong).toColor4())
            outMats[i].setOpacity(if (i == s.focusSlot) 1f else 0.35f)
        }
        var maxNorm = 1e-6f
        for (l in 0 until Config.N_LAYERS) for (h in 0 until Config.N_HEADS) maxNorm = maxOf(maxNorm, trace.headOutputNorm(l, h, query))
        for (l in 0 until Config.N_LAYERS) for (h in 0 until Config.N_HEADS) {
            val i = l * Config.N_HEADS + h
            val on = s.mask[l, h]
            headMats[i].setBaseColor((if (on) Palette.heads[h] else Palette.off).toColor4())
            headMats[i].setOpacity(if (on) 0.95f else 0.3f)
            val headAt = BrainLayout.head(l, h)
            for (src in 0 until Config.SEQ) {
                val weight = if (on && src <= query) trace.attention(l, h, query, src) else 0f
                readBeams[i * Config.SEQ + src].show(BrainLayout.token(src), headAt, weight)
            }
            // How strongly this head wrote at the focused position, relative to the strongest head.
            val wrote = if (on) trace.headOutputNorm(l, h, query) / maxNorm else 0f
            writeBeams[i].show(headAt, BrainLayout.output(s.focusSlot), wrote)
        }
    }

    fun dispose() {
        if (!built) return
        root.removeFromParent()
        root.destroy()
        built = false
    }

    private fun orb(mesh: MeshResource, at: Vec3, color: Color): UnlitMaterial {
        val mat = material(color, BlendingMode.TRANSPARENT)
        root.addChild(ModelEntity(mesh, mat).also { it.place(at) })
        return mat
    }

    private fun beam(mesh: MeshResource, color: Color): Pair<Entity, UnlitMaterial> {
        val mat = material(color, BlendingMode.TRANSPARENT)
        val e = ModelEntity(mesh, mat)
        e.enabled = false
        root.addChild(e)
        return e to mat
    }

    private fun Pair<Entity, UnlitMaterial>.show(from: Vec3, to: Vec3, weight: Float) {
        val (entity, mat) = this
        if (!BeamStyle.visible(weight)) { entity.enabled = false; return }
        val pose = Beams.between(from, to)
        val r = BeamStyle.radius(weight)
        entity.transform().apply {
            setPosition(pose.center.v())
            setQuaternion(Quat(pose.rotation.x, pose.rotation.y, pose.rotation.z, pose.rotation.w))
            setScaleVector(Vector3(r, pose.length, r))
        }
        mat.setOpacity(BeamStyle.opacity(weight))
        entity.enabled = true
    }

    private fun material(color: Color, mode: BlendingMode): UnlitMaterial =
        UnlitMaterial.create(mode).apply { setBaseColor(color.toColor4()) }

    private fun Entity.transform(): TransformComponent =
        components[TransformComponent::class.java] ?: TransformComponent().also { components.set(it) }

    private fun Entity.place(at: Vec3) = transform().setPosition(at.v())
    private fun Vec3.v() = Vector3(x, y, z)
    private fun Color.toColor4() = Color4(red, green, blue, alpha)
}
