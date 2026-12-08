package dev.headroom.app

import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import com.pico.spatial.ui.design.PicoTheme
import com.pico.spatial.ui.foundation.dsl.DefaultWindowContainer
import com.pico.spatial.ui.foundation.dsl.Form
import com.pico.spatial.ui.foundation.dsl.Placement
import com.pico.spatial.ui.foundation.dsl.PlacementContext
import com.pico.spatial.ui.foundation.dsl.SpatialAppScope
import com.pico.spatial.ui.foundation.dsl.WindowContainer
import com.pico.spatial.ui.foundation.dsl.WindowContainerSize
import com.pico.spatial.ui.foundation.dsl.WorldScale
import com.pico.spatial.ui.platform.resize.ContainerResizeType
import dev.headroom.app.ui.ConsoleWindow
import dev.headroom.app.ui.EvidenceWindow
import dev.headroom.app.ui.ModelVolume

const val MODEL_VOLUME_ID = "model_volume"
const val EVIDENCE_WINDOW_ID = "evidence"
private val VOLUME = 1200.dp
private const val CONSOLE_ID = "Console" // the default container id declared in AndroidManifest.xml

private fun PlacementContext.console() = containers.firstOrNull { it.id == CONSOLE_ID } ?: containers.firstOrNull()

/** Three containers in the Shared Space: the console, the walk-around model, and the evidence sheet. */
fun mainApp(scope: SpatialAppScope) =
    with(scope) {
        DefaultWindowContainer {
            PicoTheme { ConsoleWindow(Modifier.windowConstraints(width = 1280.dp, height = 720.dp)) }
        }
        WindowContainer(
            id = MODEL_VOLUME_ID,
            resizeType = ContainerResizeType.ContentSize,
            defaultSize = WindowContainerSize(width = VOLUME, height = VOLUME, depth = VOLUME),
            form = Form.Volumetric,
            worldScale = WorldScale.Fixed,
            enableMaterialBackground = false,
            // Open beside the console, never on top of it.
            placement = { console()?.let { Placement.right(it, 48.dp) } ?: Placement.none() },
        ) {
            PicoTheme { ModelVolume(Modifier.windowConstraints(width = VOLUME, height = VOLUME, depth = VOLUME)) }
        }
        WindowContainer(
            id = EVIDENCE_WINDOW_ID,
            resizeType = ContainerResizeType.ContentSize,
            defaultSize = WindowContainerSize(760.dp, 720.dp),
            placement = { console()?.let { Placement.left(it, 48.dp) } ?: Placement.none() },
        ) {
            PicoTheme { EvidenceWindow(Modifier.windowConstraints(width = 760.dp, height = 720.dp)) }
        }
    }
