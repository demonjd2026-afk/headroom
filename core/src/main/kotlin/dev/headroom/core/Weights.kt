package dev.headroom.core

import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest

/** Model hyper-parameters. Must match `model/headroom_model.py`. */
object Config {
    const val N_DIGITS = 6
    const val SEP = 10
    const val VOCAB = 11
    const val SEQ = 12
    const val D_MODEL = 32
    const val N_HEADS = 4
    const val D_HEAD = 8
    const val D_MLP = 64
    const val N_LAYERS = 2
    const val LN_EPS = 1e-5f
}

class WeightsException(message: String) : Exception(message)

/** One transformer block's parameters, as flat row-major arrays. */
class BlockWeights(
    val ln1g: FloatArray, val ln1b: FloatArray, val ln2g: FloatArray, val ln2b: FloatArray,
    val wq: FloatArray, val wk: FloatArray, val wv: FloatArray, // [H, D_MODEL, D_HEAD]
    val wo: FloatArray, // [H, D_HEAD, D_MODEL]
    val w1: FloatArray, val b1: FloatArray, // [D_MODEL, D_MLP], [D_MLP]
    val w2: FloatArray, val b2: FloatArray, // [D_MLP, D_MODEL], [D_MODEL]
)

class Weights private constructor(
    val tok: FloatArray, // [VOCAB, D_MODEL]
    val pos: FloatArray, // [SEQ, D_MODEL]
    val lnfg: FloatArray, val lnfb: FloatArray,
    val wu: FloatArray, // [D_MODEL, VOCAB]
    val blocks: List<BlockWeights>,
    val sha256: String,
) {
    companion object {
        private const val RES = "/headroom/headroom.weights"
        private const val RES_SHA = "/headroom/headroom.weights.sha256"

        /** Number of float32 values the file must contain, derived from [Config]. */
        val EXPECTED_FLOATS: Int = with(Config) {
            val block = 4 * D_MODEL + 3 * N_HEADS * D_MODEL * D_HEAD + N_HEADS * D_HEAD * D_MODEL +
                D_MODEL * D_MLP + D_MLP + D_MLP * D_MODEL + D_MODEL
            VOCAB * D_MODEL + SEQ * D_MODEL + 2 * D_MODEL + D_MODEL * VOCAB + N_LAYERS * block
        }

        /** Loads the weights bundled with the app and checks them against the bundled SHA-256. */
        fun loadBundled(): Weights {
            val bytes = Weights::class.java.getResourceAsStream(RES)?.use { it.readBytes() }
                ?: throw WeightsException("bundled weights are missing")
            val expected = Weights::class.java.getResourceAsStream(RES_SHA)?.use { it.readBytes() }
                ?.toString(Charsets.US_ASCII)?.trim()
                ?: throw WeightsException("bundled weights hash is missing")
            return parse(bytes, expected)
        }

        /** Parses a little-endian float32 blob. Rejects wrong size, wrong hash and non-finite values. */
        fun parse(bytes: ByteArray, expectedSha256: String?): Weights {
            if (bytes.size != EXPECTED_FLOATS * 4) {
                throw WeightsException("weights are ${bytes.size} bytes, expected ${EXPECTED_FLOATS * 4}")
            }
            val sha = MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }
            if (expectedSha256 != null && !sha.equals(expectedSha256, ignoreCase = true)) {
                throw WeightsException("weights hash mismatch")
            }
            val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
            fun take(n: Int): FloatArray {
                val a = FloatArray(n)
                buf.get(a)
                if (a.any { !it.isFinite() }) throw WeightsException("weights contain a non-finite value")
                return a
            }
            with(Config) {
                // Order must match state_to_numpy() in model/headroom_model.py.
                val tok = take(VOCAB * D_MODEL)
                val pos = take(SEQ * D_MODEL)
                val lnfg = take(D_MODEL)
                val lnfb = take(D_MODEL)
                val wu = take(D_MODEL * VOCAB)
                val blocks = List(N_LAYERS) {
                    BlockWeights(
                        ln1g = take(D_MODEL), ln1b = take(D_MODEL), ln2g = take(D_MODEL), ln2b = take(D_MODEL),
                        wq = take(N_HEADS * D_MODEL * D_HEAD), wk = take(N_HEADS * D_MODEL * D_HEAD),
                        wv = take(N_HEADS * D_MODEL * D_HEAD), wo = take(N_HEADS * D_HEAD * D_MODEL),
                        w1 = take(D_MODEL * D_MLP), b1 = take(D_MLP), w2 = take(D_MLP * D_MODEL), b2 = take(D_MODEL),
                    )
                }
                return Weights(tok, pos, lnfg, lnfb, wu, blocks, sha)
            }
        }
    }
}
