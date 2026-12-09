package dev.headroom.core

import kotlin.math.exp
import kotlin.math.sqrt

/**
 * Which attention heads are switched on. `true` = the head runs, `false` = its output is replaced by
 * zeros (zero-ablation, Michel et al. 2019). Because each head's output is added to the residual
 * stream independently, this removes exactly that head's term and nothing else.
 */
class HeadMask private constructor(private val bits: BooleanArray) {
    operator fun get(layer: Int, head: Int): Boolean = bits[index(layer, head)]
    fun toggled(layer: Int, head: Int): HeadMask =
        HeadMask(bits.copyOf().also { it[index(layer, head)] = !it[index(layer, head)] })
    val activeCount: Int get() = bits.count { it }
    /** The mask as one number: bit (layer * 4 + head) is set when that head is kept. Indexes evals E7. */
    val code: Int get() = bits.foldIndexed(0) { i, acc, kept -> if (kept) acc or (1 shl i) else acc }
    val isFull: Boolean get() = bits.all { it }
    override fun equals(other: Any?) = other is HeadMask && bits.contentEquals(other.bits)
    override fun hashCode() = bits.contentHashCode()

    companion object {
        val ALL = HeadMask(BooleanArray(Config.N_LAYERS * Config.N_HEADS) { true })
        fun of(bits: BooleanArray): HeadMask {
            require(bits.size == Config.N_LAYERS * Config.N_HEADS) { "mask needs ${Config.N_LAYERS * Config.N_HEADS} entries" }
            return HeadMask(bits.copyOf())
        }
        private fun index(layer: Int, head: Int): Int {
            require(layer in 0 until Config.N_LAYERS) { "layer out of range: $layer" }
            require(head in 0 until Config.N_HEADS) { "head out of range: $head" }
            return layer * Config.N_HEADS + head
        }
    }
}

/** Everything one forward pass computed. Nothing here is estimated or smoothed for display. */
class Trace(
    val length: Int,
    private val logits: FloatArray, // [T, VOCAB]
    private val attention: FloatArray, // [L, H, T, T]
    private val headNorms: FloatArray, // [L, H, T]
    private val headOut: FloatArray, // [L, H, T, D_MODEL]: what each head wrote into the residual stream
) {
    /**
     * How much head ([layer], [head])'s output at [position] differs between this pass and [other]:
     * the length of the difference, as a share of the length of this pass's output. 0 = unchanged.
     */
    fun headOutputChange(other: Trace, layer: Int, head: Int, position: Int): Float {
        require(other.length == length) { "traces of different length" }
        val o = ((layer * Config.N_HEADS + head) * length + position) * Config.D_MODEL
        var diff = 0f
        for (d in 0 until Config.D_MODEL) { val x = headOut[o + d] - other.headOut[o + d]; diff += x * x }
        val norm = headOutputNorm(layer, head, position)
        return if (norm < 1e-6f) 0f else sqrt(diff) / norm
    }

    fun logit(position: Int, token: Int): Float = logits[position * Config.VOCAB + token]

    /** Softmax over the vocabulary at [position]. */
    fun probabilities(position: Int): FloatArray {
        val o = position * Config.VOCAB
        var mx = Float.NEGATIVE_INFINITY
        for (v in 0 until Config.VOCAB) mx = maxOf(mx, logits[o + v])
        val e = FloatArray(Config.VOCAB) { exp(logits[o + it] - mx) }
        val s = e.sum()
        return FloatArray(Config.VOCAB) { e[it] / s }
    }

    fun argmax(position: Int): Int {
        val o = position * Config.VOCAB
        var best = 0
        for (v in 1 until Config.VOCAB) if (logits[o + v] > logits[o + best]) best = v
        return best
    }

    /** Attention weight head ([layer], [head]) puts on [source] when computing position [query]. */
    fun attention(layer: Int, head: Int, query: Int, source: Int): Float =
        attention[((layer * Config.N_HEADS + head) * length + query) * length + source]

    /** L2 norm of what the head wrote into the residual stream at [position] (0 when ablated). */
    fun headOutputNorm(layer: Int, head: Int, position: Int): Float =
        headNorms[(layer * Config.N_HEADS + head) * length + position]
}

/** A plain-Kotlin, dependency-free forward pass. Tested against a float64 NumPy reference. */
class Transformer(private val w: Weights) {

    fun forward(tokens: IntArray, mask: HeadMask = HeadMask.ALL): Trace = with(Config) {
        require(tokens.isNotEmpty() && tokens.size <= SEQ) { "need 1..$SEQ tokens, got ${tokens.size}" }
        require(tokens.all { it in 0 until VOCAB }) { "token out of range" }
        val t = tokens.size
        val x = FloatArray(t * D_MODEL)
        for (i in 0 until t) for (d in 0 until D_MODEL) {
            x[i * D_MODEL + d] = w.tok[tokens[i] * D_MODEL + d] + w.pos[i * D_MODEL + d]
        }
        val attnOut = FloatArray(N_LAYERS * N_HEADS * t * t)
        val normOut = FloatArray(N_LAYERS * N_HEADS * t)
        val vecOut = FloatArray(N_LAYERS * N_HEADS * t * D_MODEL)
        val h = FloatArray(t * D_MODEL)
        val q = FloatArray(t * D_HEAD)
        val k = FloatArray(t * D_HEAD)
        val v = FloatArray(t * D_HEAD)
        val z = FloatArray(D_HEAD)
        val row = FloatArray(t)
        val add = FloatArray(t * D_MODEL)
        val hidden = FloatArray(D_MLP)
        val scale = 1f / sqrt(D_HEAD.toFloat())

        for (l in 0 until N_LAYERS) {
            val b = w.blocks[l]
            layerNorm(x, h, t, b.ln1g, b.ln1b)
            add.fill(0f)
            for (hd in 0 until N_HEADS) {
                project(h, b.wq, hd, q, t)
                project(h, b.wk, hd, k, t)
                project(h, b.wv, hd, v, t)
                for (i in 0 until t) {
                    // causal attention: position i may look at positions 0..i
                    var mx = Float.NEGATIVE_INFINITY
                    for (j in 0..i) {
                        var s = 0f
                        for (e in 0 until D_HEAD) s += q[i * D_HEAD + e] * k[j * D_HEAD + e]
                        row[j] = s * scale
                        mx = maxOf(mx, row[j])
                    }
                    var sum = 0f
                    for (j in 0..i) { row[j] = exp(row[j] - mx); sum += row[j] }
                    z.fill(0f)
                    val ao = ((l * N_HEADS + hd) * t + i) * t
                    for (j in 0..i) {
                        val a = row[j] / sum
                        attnOut[ao + j] = a
                        for (e in 0 until D_HEAD) z[e] += a * v[j * D_HEAD + e]
                    }
                    if (mask[l, hd]) {
                        var n2 = 0f
                        for (d in 0 until D_MODEL) {
                            var o = 0f
                            for (e in 0 until D_HEAD) o += z[e] * b.wo[(hd * D_HEAD + e) * D_MODEL + d]
                            add[i * D_MODEL + d] += o
                            vecOut[((l * N_HEADS + hd) * t + i) * D_MODEL + d] = o
                            n2 += o * o
                        }
                        normOut[(l * N_HEADS + hd) * t + i] = sqrt(n2)
                    }
                }
            }
            for (i in x.indices) x[i] += add[i]
            layerNorm(x, h, t, b.ln2g, b.ln2b)
            for (i in 0 until t) {
                for (m in 0 until D_MLP) {
                    var s = b.b1[m]
                    for (d in 0 until D_MODEL) s += h[i * D_MODEL + d] * b.w1[d * D_MLP + m]
                    hidden[m] = if (s > 0f) s else 0f
                }
                for (d in 0 until D_MODEL) {
                    var s = b.b2[d]
                    for (m in 0 until D_MLP) s += hidden[m] * b.w2[m * D_MODEL + d]
                    x[i * D_MODEL + d] += s
                }
            }
        }
        layerNorm(x, h, t, w.lnfg, w.lnfb)
        val logits = FloatArray(t * VOCAB)
        for (i in 0 until t) for (o in 0 until VOCAB) {
            var s = 0f
            for (d in 0 until D_MODEL) s += h[i * D_MODEL + d] * w.wu[d * VOCAB + o]
            logits[i * VOCAB + o] = s
        }
        Trace(t, logits, attnOut, normOut, vecOut)
    }

    private fun project(h: FloatArray, m: FloatArray, head: Int, out: FloatArray, t: Int) = with(Config) {
        for (i in 0 until t) for (e in 0 until D_HEAD) {
            var s = 0f
            for (d in 0 until D_MODEL) s += h[i * D_MODEL + d] * m[(head * D_MODEL + d) * D_HEAD + e]
            out[i * D_HEAD + e] = s
        }
    }

    private fun layerNorm(x: FloatArray, out: FloatArray, t: Int, g: FloatArray, b: FloatArray) = with(Config) {
        for (i in 0 until t) {
            var mean = 0f
            for (d in 0 until D_MODEL) mean += x[i * D_MODEL + d]
            mean /= D_MODEL
            var varr = 0f
            for (d in 0 until D_MODEL) { val c = x[i * D_MODEL + d] - mean; varr += c * c }
            val inv = 1f / sqrt(varr / D_MODEL + LN_EPS)
            for (d in 0 until D_MODEL) out[i * D_MODEL + d] = (x[i * D_MODEL + d] - mean) * inv * g[d] + b[d]
        }
    }
}
