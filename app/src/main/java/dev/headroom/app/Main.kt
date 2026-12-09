package dev.headroom.app

import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import com.pico.spatial.ui.design.PicoTheme
import com.pico.spatial.ui.foundation.dsl.DefaultWindowContainer
import com.pico.spatial.ui.foundation.dsl.Form
import com.pico.spatial.ui.foundation.dsl.SpatialAppScope
import com.pico.spatial.ui.foundation.dsl.WindowContainer
import com.pico.spatial.ui.foundation.dsl.WindowContainerSize
import com.pico.spatial.ui.foundation.dsl.WorldScale
import com.pico.spatial.ui.platform.resize.ContainerResizeType
import dev.headroom.app.ui.ConsoleWindow
import dev.headroom.app.ui.ModelVolume

const val MODEL_VOLUME_ID = "model_volume"
const val MODEL_VOLUME_TAG = "main" // one instance only
private val VOLUME = 2100.dp // see BrainLayout.VOLUME_HALF_EXTENT

/** Two containers in the Shared Space: the console (lab, model and evidence pages) and the optional 3D model. */
fun mainApp(scope: SpatialAppScope) =
    with(scope) {
        DefaultWindowContainer {
            PicoTheme { ConsoleWindow(Modifier.windowConstraints(width = 1280.dp, height = 800.dp)) }
        }
        WindowContainer(
            id = MODEL_VOLUME_ID,
            resizeType = ContainerResizeType.ContentSize,
            defaultSize = WindowContainerSize(width = VOLUME, height = VOLUME, depth = VOLUME),
            form = Form.Volumetric,
            worldScale = WorldScale.Fixed,
            enableMaterialBackground = false,
        ) {
            PicoTheme { ModelVolume(Modifier.windowConstraints(width = VOLUME, height = VOLUME, depth = VOLUME)) }
        }
    }
