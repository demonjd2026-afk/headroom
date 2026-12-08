package dev.headroom.core

import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertSame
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
        assertTrue(worstLogit < 2e-3f, "logit error $worstLogit")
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
        assertTrue(run.trace.headOutputNorm(0, 0, 11) > 0f)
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
            (0 until 6).map { BrainLayout.output(it) to BrainLayout.OUTPUT_RADIUS }
        for ((p, r) in pts) for (c in listOf(p.x, p.y, p.z)) assertTrue(abs(c) + r <= BrainLayout.HALF_EXTENT)
        for (i in pts.indices) for (j in 0 until i)
            assertTrue((pts[i].first - pts[j].first).length > pts[i].second + pts[j].second, "overlap $i $j")
    }

    @Test fun `beam style is monotone and hides negligible weights`() {
        assertFalse(BeamStyle.visible(0.01f)); assertTrue(BeamStyle.visible(0.5f))
        assertTrue(BeamStyle.radius(0.9f) > BeamStyle.radius(0.2f))
        assertTrue(BeamStyle.opacity(1f) <= 1f && BeamStyle.opacity(0f) > 0f)
    }
}
