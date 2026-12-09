package dev.headroom.core

import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertSame
import kotlin.test.assertNull
import kotlin.test.assertTrue

class CoreTest {
    private val weights = Weights.loadBundled()
    private val model = Transformer(weights)
    private val sorter = Sorter(model)

    private fun res(name: String) = javaClass.getResource("/$name")!!.readText().trim().lines()
    private fun mask(s: String) = HeadMask.of(s.split(" ").map { it == "1" }.toBooleanArray())

    @Test fun `forward pass matches the float64 reference, with and without ablation`() {
        var worstLogit = 0f; var worstAttn = 0f
        for (line in res("forward.txt")) {
            val (tk, mk, lg, at) = line.split("|")
            val tokens = tk.split(" ").map { it.toInt() }.toIntArray()
            val t = tokens.size
            val trace = model.forward(tokens, mask(mk))
            val logits = lg.split(" ").map { it.toFloat() }
            for (p in 0 until t) for (v in 0 until Config.VOCAB)
                worstLogit = maxOf(worstLogit, abs(trace.logit(p, v) - logits[p * Config.VOCAB + v]))
            val attn = at.split(" ").map { it.toFloat() }
            var i = 0
            for (l in 0 until Config.N_LAYERS) for (h in 0 until Config.N_HEADS) for (q in 0 until t) for (s in 0 until t)
                worstAttn = maxOf(worstAttn, abs(trace.attention(l, h, q, s) - attn[i++]))
        }
        println("max |logit err| = $worstLogit, max |attention err| = $worstAttn")
        assertTrue(worstLogit < 2e-4f, "logit error $worstLogit")
        assertTrue(worstAttn < 1e-4f, "attention error $worstAttn")
    }

    @Test fun `greedy decoding matches the reference on 400 cases including ablated ones`() {
        for (line in res("greedy.txt")) {
            val (d, mk, o) = line.split("|")
            val run = sorter.run(d.split(" ").map { it.toInt() }.toIntArray(), mask(mk))
            assertEquals(o.split(" ").map { it.toInt() }, run.slots.map { it.predicted }, "digits $d mask $mk")
        }
    }

    @Test fun `intact model sorts 20000 random inputs`() {
        val r = kotlin.random.Random(42)
        repeat(20_000) {
            val d = IntArray(6) { r.nextInt(10) }
            assertTrue(sorter.run(d).allCorrect, "failed on ${d.toList()}")
        }
    }

    @Test fun `attention rows are causal and sum to one`() {
        val t = sorter.run(intArrayOf(3, 1, 4, 1, 5, 9)).trace
        for (l in 0 until 2) for (h in 0 until 4) for (q in 0 until t.length) {
            var s = 0f
            for (j in 0 until t.length) {
                val a = t.attention(l, h, q, j)
                if (j > q) assertEquals(0f, a) else assertTrue(a >= 0f)
                s += a
            }
            assertTrue(abs(s - 1f) < 1e-5f)
        }
    }

    @Test fun `an ablated head writes nothing and every other head still writes`() {
        val run = sorter.run(intArrayOf(3, 1, 4, 1, 5, 9), HeadMask.ALL.toggled(0, 3))
        for (p in 0 until run.trace.length) assertEquals(0f, run.trace.headOutputNorm(0, 3, p))
        for (l in 0 until 2) for (h in 0 until 4) {
            if (l == 0 && h == 3) continue
            for (p in 0 until run.trace.length) assertTrue(run.trace.headOutputNorm(l, h, p) > 0f, "L$l H$h wrote nothing at $p")
        }
    }

    @Test fun `the final trace equals each earlier step's trace on the shared prefix`() {
        val run = sorter.run(intArrayOf(8, 0, 6, 6, 2, 7))
        val prefix = model.forward(run.inputTokens.copyOf(8))
        for (p in 0 until 8) for (v in 0 until Config.VOCAB)
            assertTrue(abs(prefix.logit(p, v) - run.trace.logit(p, v)) < 1e-4f)
    }

    @Test fun `bad input is rejected`() {
        assertFailsWith<IllegalArgumentException> { sorter.run(intArrayOf(1, 2, 3)) }
        assertFailsWith<IllegalArgumentException> { sorter.run(intArrayOf(1, 2, 3, 4, 5, 10)) }
        assertFailsWith<IllegalArgumentException> { sorter.run(intArrayOf(1, 2, 3, 4, 5, -1)) }
        assertFailsWith<IllegalArgumentException> { model.forward(IntArray(13)) }
        assertFailsWith<IllegalArgumentException> { model.forward(intArrayOf(11)) }
        assertFailsWith<IllegalArgumentException> { HeadMask.ALL.toggled(2, 0) }
        assertFailsWith<IllegalArgumentException> { HeadMask.of(BooleanArray(3)) }
    }

    @Test fun `corrupt weights are rejected`() {
        val bytes = javaClass.getResourceAsStream("/headroom/headroom.weights")!!.readBytes()
        assertFailsWith<WeightsException> { Weights.parse(bytes.copyOf(bytes.size - 4), null) }
        assertFailsWith<WeightsException> { Weights.parse(bytes.copyOf().also { it[100] = (it[100] + 1).toByte() }, weights.sha256) }
        val nan = bytes.copyOf().also { it[0] = 0; it[1] = 0; it[2] = 0xC0.toByte(); it[3] = 0x7F }
        assertFailsWith<WeightsException> { Weights.parse(nan, null) }
        assertEquals(Weights.EXPECTED_FLOATS * 4, bytes.size)
    }

    @Test fun `lab reducer is pure and ignores invalid actions`() {
        val lab = Lab(sorter)
        val s0 = lab.initial()
        assertTrue(s0.run.allCorrect)
        assertSame(s0, lab.reduce(s0, LabAction.SetDigit(9, 1)))
        assertSame(s0, lab.reduce(s0, LabAction.SetDigit(0, 12)))
        assertSame(s0, lab.reduce(s0, LabAction.ToggleHead(5, 0)))
        assertSame(s0, lab.reduce(s0, LabAction.Focus(6)))
        assertSame(s0, lab.reduce(s0, LabAction.RestoreHeads))
        val s1 = lab.reduce(s0, LabAction.ToggleHead(0, 3))
        assertFalse(s1.mask[0, 3]); assertTrue(s0.mask[0, 3])
        assertEquals(s0.run.slots, lab.reduce(s1, LabAction.RestoreHeads).run.slots)
        assertEquals(lab.reduce(s0, LabAction.Shuffle(7)).digits, lab.reduce(s0, LabAction.Shuffle(7)).digits)
        assertEquals(3, lab.reduce(s0, LabAction.Focus(3)).focusSlot)
        assertEquals(listOf(7, 2, 9, 2, 0, 4), lab.reduce(s0, LabAction.SetDigit(5, 4)).digits)
    }

    @Test fun `beam pose points a +Y cylinder from a to b`() {
        val r = kotlin.random.Random(1)
        fun v() = Vec3(r.nextFloat() - .5f, r.nextFloat() - .5f, r.nextFloat() - .5f)
        val cases = List(200) { v() to v() } + listOf(Vec3(0f, 1f, 0f) to Vec3(0f, -1f, 0f), Vec3(0f, 0f, 0f) to Vec3(0f, 2f, 0f))
        for ((a, b) in cases) {
            val p = Beams.between(a, b)
            val tip = p.center + p.rotation.rotate(Vec3(0f, p.length / 2, 0f))
            assertTrue((tip - b).length < 1e-4f, "tip $tip != $b")
            val q = p.rotation
            assertTrue(abs(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w - 1f) < 1e-4f)
        }
        assertEquals(0f, Beams.between(Vec3(1f, 1f, 1f), Vec3(1f, 1f, 1f)).length)
    }

    @Test fun `layout stays inside the volume and nothing overlaps`() {
        val pts = (0 until 12).map { BrainLayout.token(it) to BrainLayout.TOKEN_RADIUS } +
            (0 until 2).flatMap { l -> (0 until 4).map { BrainLayout.head(l, it) to BrainLayout.HEAD_RADIUS } } +
            (0 until 6).map { BrainLayout.output(it) to BrainLayout.OUTPUT_RADIUS } +
            BrainLayout.controls.map { it to BrainLayout.CONTROL_RADIUS }
        for ((p, r) in pts) for (c in listOf(p.x, p.y, p.z)) assertTrue(abs(c) + r <= BrainLayout.HALF_EXTENT)
        for (i in pts.indices) for (j in 0 until i)
            assertTrue((pts[i].first - pts[j].first).length > pts[i].second + pts[j].second, "overlap $i $j")
    }

    @Test fun `beam style is monotone and hides negligible weights`() {
        assertFalse(BeamStyle.visible(0.01f)); assertTrue(BeamStyle.visible(0.5f))
        assertTrue(BeamStyle.radius(0.9f) > BeamStyle.radius(0.2f))
        assertTrue(BeamStyle.opacity(1f) <= 1f && BeamStyle.opacity(0f) > 0f)
    }

    @Test fun `layers recede from the viewer so the model has depth`() {
        val tokenZ = BrainLayout.token(5).z; val l1 = BrainLayout.head(0, 1).z; val l2 = BrainLayout.head(1, 1).z; val out = BrainLayout.output(2).z
        assertTrue(tokenZ > l1 && l1 > l2 && l2 > out, "$tokenZ $l1 $l2 $out")
        assertTrue(tokenZ - out > 0.25f)
    }

    @Test fun `motion timing`() {
        assertEquals(0f, Motion.phase(0f)); assertTrue(abs(Motion.phase(Motion.CYCLE_SECONDS * 2.25f) - 0.25f) < 1e-4f)
        assertTrue(Motion.phase(-0.1f) in 0f..1f)
        for (i in 0..100) {
            val p = i / 100f * 0.999f
            val r = Motion.readPulse(p); val w = Motion.writePulse(p)
            assertTrue((r >= 0f) != (w >= 0f), "exactly one leg is active at $p")
            assertTrue(r <= 1f && w <= 1f)
        }
        var v = 1f
        repeat(120) { v = Motion.approach(v, 0f, 1f / 60f) }
        assertTrue(v < 0.001f)
        assertEquals(0.5f, Motion.approach(0.5f, 1f, 0f)); assertTrue(Motion.approach(0f, 1f, 100f) <= 1f)
        assertEquals(1f, Motion.flashScale(-1f)); assertEquals(1f, Motion.flashScale(Motion.FLASH_SECONDS))
        assertTrue(Motion.flashScale(Motion.FLASH_SECONDS / 2) > 1.5f)
        assertEquals(Vec3(1f, 2f, 3f), Motion.lerp(Vec3(0f, 0f, 0f), Vec3(2f, 4f, 6f), 0.5f))
    }

    @Test fun `tones are bounded, click-free and the right length`() {
        val pcm = Tones.render(listOf(Tones.Note(523.25f, 0.09f), Tones.Note(392f, 0.14f)))
        assertEquals((0.09f * 44100).toInt() + (0.14f * 44100).toInt(), pcm.size)
        assertTrue(pcm.all { abs(it.toInt()) <= (0.3f * Short.MAX_VALUE).toInt() + 1 })
        assertEquals(0, pcm.first().toInt()); assertTrue(abs(pcm.last().toInt()) < 50)
        assertTrue(pcm.any { abs(it.toInt()) > 2000 })
        assertFailsWith<IllegalArgumentException> { Tones.render(emptyList()) }
        assertFailsWith<IllegalArgumentException> { Tones.render(listOf(Tones.Note(5f, 0.1f))) }
        assertFailsWith<IllegalArgumentException> { Tones.render(listOf(Tones.Note(440f, 0.1f)), volume = 2f) }
    }

    @Test fun `guide advances one step at a time and only on the right action`() {
        val lab = Lab(sorter); val s0 = lab.initial()
        var g = GuideProgress()
        assertEquals(GuideStep.CHANGE_DIGITS, g.step)
        g = g.after(LabAction.Focus(2), lab.reduce(s0, LabAction.Focus(2))); assertEquals(GuideStep.CHANGE_DIGITS, g.step)
        g = g.after(LabAction.Shuffle(1), lab.reduce(s0, LabAction.Shuffle(1))); assertEquals(GuideStep.OPEN_MODEL, g.step)
        g = g.copy(openedModel = true); assertEquals(GuideStep.REMOVE_HEAD, g.step)
        val off = lab.reduce(s0, LabAction.ToggleHead(0, 3))
        g = g.after(LabAction.ToggleHead(0, 3), off); assertEquals(GuideStep.OPEN_EVIDENCE, g.step)
        // running a test on the device is itself looking at the evidence
        g = g.afterSpotCheck(HeadMask.ALL.toggled(0, 3), 500, 30); assertEquals(GuideStep.CHALLENGE, g.step)
        // challenge one: exactly one head out and at least 90% sorted
        assertEquals(GuideStep.CHALLENGE, g.afterSpotCheck(HeadMask.ALL, 500, 500).step)
        assertEquals(GuideStep.CHALLENGE, g.afterSpotCheck(HeadMask.ALL.toggled(1, 2), 500, 440).step)
        g = g.afterSpotCheck(HeadMask.ALL.toggled(1, 2), 500, 499); assertEquals(GuideStep.LIMIT, g.step)
        // challenge two: exactly two heads out and at least 80% sorted
        assertEquals(GuideStep.LIMIT, g.afterSpotCheck(HeadMask.ALL.toggled(1, 2).toggled(0, 1), 500, 333).step)
        assertEquals(GuideStep.LIMIT, g.afterSpotCheck(HeadMask.ALL.toggled(1, 2), 500, 500).step)
        assertEquals(GuideStep.DONE, g.afterSpotCheck(HeadMask.ALL.toggled(1, 2).toggled(1, 0), 500, 446).step)
        // going straight to a working pair, without the single-head step, also finishes
        assertEquals(GuideStep.DONE, GuideProgress(true, true, true, true).afterSpotCheck(HeadMask.ALL.toggled(1, 2).toggled(1, 0), 500, 452).step)
        val back = lab.reduce(off, LabAction.ToggleHead(0, 3))
        assertFalse(GuideProgress().after(LabAction.ToggleHead(0, 3), back).removedHead)
        // someone who removes a head before ever shuffling is not sent back to "press Shuffle"
        assertEquals(GuideStep.OPEN_MODEL, GuideProgress().after(LabAction.ToggleHead(0, 3), off).step)
    }

    @Test fun `spot check agrees with the offline ablation measurements`() {
        assertEquals(1000, sorter.countSorted(HeadMask.ALL, 1000, 1L))
        // evals/results.json: 5.9% with layer 1 head 4 removed, 99.9% with layer 2 head 3 removed
        val l1h4 = sorter.countSorted(HeadMask.ALL.toggled(0, 3), 4000, 2L) / 4000f
        assertTrue(l1h4 in 0.04f..0.08f, "got $l1h4")
        assertTrue(sorter.countSorted(HeadMask.ALL.toggled(1, 2), 2000, 3L) >= 1990)
        assertEquals(sorter.countSorted(HeadMask.ALL.toggled(0, 0), 300, 9L), sorter.countSorted(HeadMask.ALL.toggled(0, 0), 300, 9L))
        assertFailsWith<IllegalArgumentException> { sorter.countSorted(HeadMask.ALL, 0, 1L) }
    }

    @Test fun `shuffle always changes the digits, even when the same seed is used twice`() {
        val lab = Lab(sorter)
        var s = lab.initial()
        repeat(50) {
            val next = lab.reduce(s, LabAction.Shuffle(1L))
            assertTrue(next.digits != s.digits, "shuffle left ${s.digits} unchanged")
            assertTrue(next.digits.all { it in 0..9 } && next.digits.size == 6)
            s = next
        }
    }

    @Test fun `influence is the measured effect of removing each head, and narration ranks by it`() {
        val mask = HeadMask.ALL.toggled(1, 0)
        val run = sorter.run(intArrayOf(6, 8, 4, 0, 5, 8), mask)
        val influence = sorter.influence(run)
        for (slot in 0 until 6) {
            val q = run.queryPosition(slot); val digit = run.slots[slot].predicted
            val base = run.trace.probabilities(q)[digit]
            assertEquals(0f, influence.drop(slot, 1, 0), "a removed head has no further influence")
            for (l in 0 until 2) for (h in 0 until 4) {
                if (!mask[l, h]) continue
                // recompute independently: remove that head too and read the confidence again
                val without = model.forward(run.inputTokens, mask.toggled(l, h)).probabilities(q)[digit]
                assertTrue(abs(influence.drop(slot, l, h) - (base - without)) < 1e-6f)
                assertTrue(influence.relative(slot, l, h) in 0f..1f)
            }
            val facts = Narration.mostInfluential(run, influence, slot, 8)
            assertEquals(7, facts.size)
            assertTrue(facts.none { it.layer == 1 && it.head == 0 })
            assertEquals(facts.sortedByDescending { it.drop }, facts)
            for (f in facts) {
                assertTrue(f.source in 0..q && f.share in 0f..1f)
                assertEquals(run.trace.attention(f.layer, f.head, q, f.source), f.share)
                for (p in 0..q) assertTrue(run.trace.attention(f.layer, f.head, q, p) <= f.share)
                assertTrue(abs(f.confidence - base) < 1e-6f && abs(f.drop - influence.drop(slot, f.layer, f.head)) < 1e-6f)
            }
        }
        assertEquals(3, Narration.mostInfluential(run, influence, 0, 3).size)
        assertFailsWith<IllegalArgumentException> { Narration.mostInfluential(run, influence, 6, 3) }
    }

    @Test fun `per-input influence agrees with the offline ablation ranking`() {
        // Offline (evals/results.json E4): layer 1 head 4 is the most damaging single removal, layer 2 head 3 the least.
        val lab = Lab(sorter); var s = lab.initial(); var critical = 0f; var spare = 0f
        repeat(300) {
            s = lab.reduce(s, LabAction.Shuffle(it.toLong()))
            for (slot in 0 until 6) { critical += maxOf(0f, s.influence.drop(slot, 0, 3)); spare += maxOf(0f, s.influence.drop(slot, 1, 2)) }
        }
        assertTrue(critical > 20 * spare, "critical=$critical spare=$spare")
    }

    @Test fun `the bundled weights are the ones the evals were run on`() {
        val results = java.io.File("../evals/results.json").readText()
        val sha = Regex("\"weights_sha256\"\\s*:\\s*\"([0-9a-f]{64})\"").find(results)!!.groupValues[1]
        assertEquals(sha, weights.sha256)
    }

    @Test fun `the scene stays inside the volume and, seen from the front, inside its dark backdrop`() {
        val k = BrainLayout.SCENE_SCALE; val limit = BrainLayout.VOLUME_HALF_EXTENT
        val b = BrainLayout.backdrop
        val halfW = BrainLayout.BACKDROP_WIDTH / 2; val halfH = BrainLayout.BACKDROP_HEIGHT / 2
        val corners = listOf(-1f, 1f).flatMap { sx -> listOf(-1f, 1f).map { sy -> Vec3(b.x + sx * halfW, b.y + sy * halfH, b.z) } }
        // (point, margin around it for its sphere and label)
        val scene = (0 until 12).map { BrainLayout.token(it) to 0.07f } + (0 until 6).map { BrainLayout.output(it) to 0.08f } +
            (0 until 2).flatMap { l -> (0 until 4).map { BrainLayout.head(l, it) to BrainLayout.HEAD_RADIUS } } +
            BrainLayout.controls.map { it to 0.045f } + listOf(BrainLayout.header to 0.03f, BrainLayout.legend to 0.078f) +
            (0 until 2).flatMap { l -> (0 until 4).map { BrainLayout.shelf(l, it) to BrainLayout.HEAD_RADIUS } }
        for (p in corners + scene.map { it.first }) for (c in listOf(p.x, p.y, p.z)) assertTrue(abs(c) * k <= limit, "$p leaves the volume")
        // Perspective: project each point from the default viewpoint onto the backdrop's plane.
        val d = BrainLayout.VIEWER_DISTANCE / k
        for ((p, margin) in scene) {
            assertTrue(p.z > b.z, "$p is behind the backdrop")
            val f = (d - b.z) / (d - p.z)
            assertTrue(abs(p.x * f) + margin * f <= halfW, "$p falls outside the backdrop sideways")
            assertTrue(p.y * f + margin * f <= b.y + halfH && p.y * f - margin * f >= b.y - halfH, "$p falls outside the backdrop vertically")
        }
    }

    @Test fun `heads send their signal one after another, evenly spread over the cycle`() {
        val phases = (0 until 8).map { Motion.phase(0.3f, it, 8) }
        assertEquals(8, phases.map { (it * 1000).toInt() }.toSet().size)
        for (i in 1 until 8) {
            val gap = (phases[i] - phases[i - 1] + 1f) % 1f
            assertTrue(abs(gap - 0.125f) < 1e-4f, "gap $gap")
        }
        assertEquals(Motion.phase(0.3f), Motion.phase(0.3f, 0, 8))
        assertFailsWith<IllegalArgumentException> { Motion.phase(0f, 8, 8) }
    }

    @Test fun `dragging turns the model within limits, and the rotation is a proper one`() {
        assertEquals(0f, Turning.yaw(0f)); assertEquals(Turning.MAX_YAW_DEGREES, Turning.yaw(1e6f)); assertEquals(-Turning.MAX_YAW_DEGREES, Turning.yaw(-1e6f))
        assertTrue(Turning.yaw(100f) > Turning.yaw(50f))
        // +90 degrees carries the axis pointing at the viewer onto +x; height is never changed
        assertTrue((Turning.rotation(90f).rotate(Vec3(0f, 0f, 1f)) - Vec3(1f, 0f, 0f)).length < 1e-5f)
        for (yaw in listOf(-40f, -7f, 13f, 40f)) {
            val p = Vec3(0.3f, -0.2f, 0.1f); val at = Turning.placed(p, yaw)
            assertEquals(p.y, at.y, 1e-6f); assertTrue(abs(at.length - p.length) < 1e-5f)
        }
        assertEquals(BrainLayout.head(0, 1), Turning.placed(BrainLayout.head(0, 1), 0f))
    }

    @Test fun `removed heads rest on a shelf outside the model, apart from everything else`() {
        val shelf = (0 until 2).flatMap { l -> (0 until 4).map { BrainLayout.shelf(l, it) } }
        val inModel = (0 until 2).flatMap { l -> (0 until 4).map { BrainLayout.head(l, it) } } + (0 until 12).map { BrainLayout.token(it) } + (0 until 6).map { BrainLayout.output(it) }
        for (i in shelf.indices) for (j in 0 until i) assertTrue((shelf[i] - shelf[j]).length > 2 * BrainLayout.HEAD_RADIUS)
        for (a in shelf) {
            for (b in inModel + BrainLayout.controls) assertTrue((a - b).length > 2.5f * BrainLayout.HEAD_RADIUS, "$a is too close to $b")
            assertTrue(abs(a.x) + BrainLayout.HEAD_RADIUS < BrainLayout.BACKDROP_WIDTH / 2)
        }
        assertEquals(BrainLayout.head(1, 2), BrainLayout.headAt(1, 2, 1f)); assertEquals(BrainLayout.shelf(1, 2), BrainLayout.headAt(1, 2, 0f))
        assertEquals(BrainLayout.headAt(0, 0, 0f), BrainLayout.headAt(0, 0, -3f))
    }

    @Test fun `sound cues follow from what happened`() {
        val lab = Lab(sorter); val s0 = lab.initial()
        val off = lab.reduce(s0, LabAction.ToggleHead(0, 3))
        assertFalse(off.run.allCorrect)
        assertEquals(Cue.REMOVE_THEN_WRONG, Cues.forAction(LabAction.ToggleHead(0, 3), s0, off))
        assertEquals(Cue.RESTORE, Cues.forAction(LabAction.ToggleHead(0, 3), off, lab.reduce(off, LabAction.ToggleHead(0, 3))))
        val off2 = lab.reduce(off, LabAction.ToggleHead(0, 0))
        assertEquals(Cue.REMOVE, Cues.forAction(LabAction.ToggleHead(0, 0), off, off2))
        assertEquals(Cue.RESTORE, Cues.forAction(LabAction.RestoreHeads, off2, lab.reduce(off2, LabAction.RestoreHeads)))
        assertEquals(Cue.TAP, Cues.forAction(LabAction.Focus(2), s0, lab.reduce(s0, LabAction.Focus(2))))
        val shuffled = lab.reduce(s0, LabAction.Shuffle(5)); assertEquals(Cue.TAP, Cues.forAction(LabAction.Shuffle(5), s0, shuffled))
    }

    @Test fun `a fully turned model stays inside the volume, in front of the backdrop, and no nearer than at rest`() {
        val points = (0 until 12).map { BrainLayout.token(it) to BrainLayout.TOKEN_RADIUS } + (0 until 6).map { BrainLayout.output(it) to BrainLayout.OUTPUT_RADIUS } +
            (0 until 2).flatMap { l -> (0 until 4).map { BrainLayout.head(l, it) to BrainLayout.HEAD_RADIUS } }
        val front = BrainLayout.backdrop.z + 0.01f
        val nearestAtRest = points.maxOf { it.first.z }
        for (yaw in listOf(-40f, -22f, -10f, -5f, 0f, 5f, 10f, 22f, 40f)) for ((p, r) in points) {
            val at = Turning.placed(p, yaw)
            assertTrue(at.z - r > front + 0.005f, "yaw $yaw: $at goes through the backdrop")
            // Nothing swings far out towards the viewer, so the model stays one object in front of its panel.
            assertTrue(at.z <= nearestAtRest + 0.24f, "yaw $yaw: $at comes too far forward")
            for (c in listOf(at.x, at.y, at.z)) assertTrue((abs(c) + r) * BrainLayout.SCENE_SCALE < BrainLayout.VOLUME_HALF_EXTENT, "yaw $yaw: $at leaves the volume")
        }
    }

    @Test fun `the challenge thresholds match what was measured for all 256 ways to remove heads`() {
        val results = java.io.File("../evals/results.json").readText()
        val list = Regex("\"accuracy_by_mask_bits\"\\s*:\\s*\\[([^\\]]*)\\]").find(results)!!.groupValues[1]
        val acc = list.split(",").map { it.trim().toFloat() }
        assertEquals(256, acc.size)
        fun out(code: Int) = 8 - Integer.bitCount(code)
        assertEquals(1f, acc[HeadMask.ALL.code]); assertEquals(255, HeadMask.ALL.code)
        assertEquals(3, (0 until 256).count { out(it) == 1 && acc[it] >= GuideProgress.SPARE_SHARE })
        assertEquals(2, (0 until 256).count { out(it) == 2 && acc[it] >= GuideProgress.PAIR_SHARE })
        // a clear gap either side of the pair threshold, so 500 random inputs cannot blur it
        assertTrue((0 until 256).filter { out(it) == 2 }.none { acc[it] in 0.70f..0.85f })
        assertTrue((0 until 256).filter { out(it) >= 3 }.all { acc[it] < 0.6f })
        // the two percentages the guide's last line states are the measured ones
        assertEquals(GuideProgress.BEST_PAIR_PERCENT, Math.round((0 until 256).filter { out(it) == 2 }.maxOf { acc[it] } * 100))
        assertEquals(GuideProgress.BEST_TRIPLE_PERCENT, Math.round((0 until 256).filter { out(it) == 3 }.maxOf { acc[it] } * 100))
        // the Kotlin model on fresh inputs agrees with the offline number for the best pair, and the mask code matches the file's bit order
        val pair = HeadMask.ALL.toggled(1, 0).toggled(1, 2)
        assertEquals(255 - (1 shl 4) - (1 shl 6), pair.code)
        val here = sorter.countSorted(pair, 4000, 5L) / 4000f
        assertTrue(abs(here - acc[pair.code]) < 0.03f, "device $here, offline ${acc[pair.code]}")
        assertTrue(abs(sorter.countSorted(HeadMask.ALL.toggled(0, 1).toggled(1, 2), 4000, 6L) / 4000f - acc[HeadMask.ALL.toggled(0, 1).toggled(1, 2).code]) < 0.03f)
    }

    @Test fun `the guide always says something that can be done where the viewer is`() {
        val lab = Lab(sorter); val s0 = lab.initial(); val broken = lab.reduce(s0, LabAction.ToggleHead(0, 3))
        val steps = listOf(
            GuideProgress(), GuideProgress(changedDigits = true), GuideProgress(true, true), GuideProgress(true, true, true),
            GuideProgress(true, true, true, true), GuideProgress(true, true, true, true, true), GuideProgress(true, true, true, true, true, true),
        )
        assertEquals(GuideStep.values().toList(), steps.map { it.step })
        for (g in steps) for (place in Place.values()) for (state in listOf(s0, broken)) {
            val line = GuideText.line(g, place, state)
            assertTrue(line.length in 20..190, "$place ${g.step}: $line")
            // there is no Shuffle on the model or evidence pages, and nothing called "press" inside the volume
            if (place == Place.MODEL || place == Place.EVIDENCE) assertFalse(line.contains("press Shuffle"), line)
            if (place == Place.VOLUME) assertFalse(line.contains("Press See how it works"), line)
        }
        assertTrue(GuideText.line(steps[3], Place.LAB, broken).contains("% sure, and it is wrong"))
        // with every head back in, the guide does not claim the input "survived" anything
        assertFalse(GuideText.line(steps[3], Place.VOLUME, s0).contains("survived")); assertTrue(GuideText.line(steps[3], Place.LAB, s0).contains("All heads are back in"))
        val shelfHeadDraggedOut = Pulling.within(BrainLayout.shelf(0, 0) + Pulling.offset(1e5f, 0f))
        assertTrue(abs(shelfHeadDraggedOut.x) + BrainLayout.HEAD_RADIUS <= BrainLayout.BACKDROP_WIDTH / 2)
        assertTrue(GuideText.line(steps[5], Place.VOLUME, broken).contains("1 head out"))
    }

    @Test fun `pulling a head moves it with the hand and only a real pull changes its place`() {
        assertEquals(0f, Pulling.offset(0f, 0f).length)
        val right = Pulling.offset(180f, 0f); assertTrue(right.x > 0.09f && right.y == 0f)
        assertTrue(right.z > 0f) // a pulled head comes towards the viewer
        assertTrue(Pulling.offset(0f, 132f).y < 0f) // display y points down, the scene's y points up
        assertFalse(Pulling.changesPlaces(Pulling.offset(40f, 40f))); assertTrue(Pulling.changesPlaces(Pulling.offset(200f, 0f)))
        val far = Pulling.offset(1e5f, -1e5f); assertTrue(abs(Vec3(far.x, far.y, 0f).length - Pulling.MAX_DISTANCE) < 1e-4f)
    }

    @Test fun `one pointer can tap a head or drag it, and never both`() {
        val g = Grab()
        assertNull(g.sample("head:0:3", 100f, 100f, true))
        assertNull(g.sample("head:0:3", 104f, 97f, true)) // a shaky hand is not a drag
        assertEquals(Grab.Event.Tap("head:0:3"), g.sample("head:0:3", 104f, 97f, false))
        // a real drag reports movement, keeps the entity it started on, and ends with a release, not a tap
        assertNull(g.sample("panel", 0f, 0f, true))
        assertEquals(Grab.Event.Drag("panel", 30f, 0f, 30f, 0f), g.sample("head:1:1", 30f, 0f, true))
        assertEquals(Grab.Event.Drag("panel", 20f, 5f, 50f, 5f), g.sample(null, 50f, 5f, true))
        assertEquals(Grab.Event.Release("panel"), g.sample(null, 50f, 5f, false))
        // moving without pressing, or pressing on nothing, does nothing
        assertNull(g.sample("head:0:0", 5f, 5f, false)); assertNull(g.sample(null, 5f, 5f, true)); assertNull(g.sample(null, 5f, 5f, false))
        // a cancelled gesture neither taps nor releases
        g.sample("back", 1f, 1f, true); g.cancel(); assertNull(g.sample("back", 1f, 1f, false))
    }

    @Test fun `the head roles shown in the 3D view are the ones measured offline`() {
        val results = java.io.File("../evals/results.json").readText()
        val block = results.substring(results.indexOf("\"E8_which_head_finds_which_answer\""))
        val rows = Regex("\\[\\s*((?:[0-9.eE+-]+\\s*,\\s*){5}[0-9.eE+-]+)\\s*\\]").findAll(block).map { m -> m.groupValues[1].split(",").map { it.trim().toFloat() } }.toList()
        assertEquals(9, rows.size) // eight heads, then the chance row
        for (i in 0 until 8) for (slot in 0 until 6) assertEquals(Math.round(rows[i][slot] * 100), HeadRoles.finds(i / 4, i % 4, slot), "head $i slot $slot")
        for (slot in 0 until 6) assertEquals(Math.round(rows[8][slot] * 100), HeadRoles.chance(slot))
        // the specialisation the app points out: layer 1 head 1 finds the first answer, layer 1 head 4 the last
        assertEquals(0 to 0, HeadRoles.best(0)); assertEquals(0 to 3, HeadRoles.best(5))
        assertTrue(HeadRoles.finds(0, 3, 5) > 4 * HeadRoles.chance(5)); assertEquals(0, HeadRoles.finds(0, 3, 0))
    }

    @Test fun `layer 1 feeding layer 2 is a measured change, and a removed head feeds nothing`() {
        val run = sorter.run(intArrayOf(7, 2, 9, 2, 0, 5), HeadMask.ALL); val inf = sorter.influence(run)
        var any = 0f
        for (slot in 0 until 6) for (a in 0 until 4) for (b in 0 until 4) {
            val f = inf.feed(slot, a, b); assertTrue(f in 0f..1f); any = maxOf(any, f)
            // it is exactly the change in the layer-2 head's output when the layer-1 head is removed
            val without = model.forward(run.inputTokens, HeadMask.ALL.toggled(0, a))
            assertEquals(run.trace.headOutputChange(without, 1, b, run.queryPosition(slot)).coerceIn(0f, 1f), f, 1e-6f)
        }
        assertTrue(any > 0.2f, "no layer-1 head changes any layer-2 head: $any")
        assertEquals(0f, run.trace.headOutputChange(run.trace, 1, 2, 8))
        // layer-1 outputs cannot depend on other layer-1 heads: removing one leaves the others untouched
        val gone = model.forward(run.inputTokens, HeadMask.ALL.toggled(0, 1))
        assertEquals(0f, run.trace.headOutputChange(gone, 0, 3, 9), 1e-6f)
        val masked = sorter.run(intArrayOf(7, 2, 9, 2, 0, 5), HeadMask.ALL.toggled(0, 2).toggled(1, 1)); val m = sorter.influence(masked)
        for (slot in 0 until 6) for (x in 0 until 4) { assertEquals(0f, m.feed(slot, 2, x)); assertEquals(0f, m.feed(slot, x, 1)) }
    }

    @Test fun `a failed challenge attempt is explained, and percentages are shown one way everywhere`() {
        val lab = Lab(sorter); val s0 = lab.initial()
        val one = lab.reduce(s0, LabAction.ToggleHead(0, 3)); val two = lab.reduce(one, LabAction.ToggleHead(1, 3))
        val challenge = GuideProgress(true, true, true, true)
        assertTrue(GuideText.line(challenge, Place.VOLUME, one, 0.048f).contains("Only 5% still sorted"))
        assertTrue(GuideText.line(challenge, Place.EVIDENCE, two, 0.40f).contains("exactly one"))
        assertTrue(GuideText.line(challenge, Place.VOLUME, one, null).startsWith("Your turn"))
        val limit = challenge.copy(sparedOne = true)
        assertTrue(GuideText.line(limit, Place.VOLUME, two, 0.41f).contains("Only 41% still sorted with that pair"))
        assertTrue(GuideText.line(limit, Place.VOLUME, two, null).contains("find two"))
        assertEquals(listOf(0, 1, 6, 50, 99, 99, 100), listOf(0f, 0.001f, 0.057f, 0.5f, 0.994f, 0.9999f, 1f).map { Percent.of(it) })
    }

    @Test fun `the number shown on each head is the accuracy lost without it, as measured offline`() {
        val results = java.io.File("../evals/results.json").readText()
        val e4 = results.substring(results.indexOf("\"E4_single_head_ablation\""), results.indexOf("\"E5_gradient_importance\""))
        val kept = Regex("\"sequence_accuracy\"\\s*:\\s*([0-9.]+)").findAll(e4).map { it.groupValues[1].toDouble() }.toList()
        assertEquals(8, kept.size)
        for (i in 0 until 8) assertEquals(100 - Math.round(kept[i] * 100).toInt(), HeadCosts.lost(i / 4, i % 4), "head $i")
        assertTrue(HeadCosts.lost(0, 3) > 90, "the head the model cannot lose"); assertEquals(0, HeadCosts.lost(1, 2), "the spare head")
    }
}
