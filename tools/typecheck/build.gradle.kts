// Type-checks the app module against the real PICO Spatial SDK and Android 15 API stubs on a plain JVM,
// with no Android SDK installed. It proves the Kotlin compiles; it does not build an APK.
// Run from the repo root:  ./gradlew -PcoreOnly :core:jar && ./gradlew -p tools/typecheck compileKotlin

import java.util.zip.ZipFile
import org.gradle.api.artifacts.transform.*
import org.gradle.api.file.FileSystemLocation
import org.jetbrains.kotlin.gradle.plugin.KotlinPlatformType

plugins {
    kotlin("jvm") version "2.0.0"
    id("org.jetbrains.kotlin.plugin.compose") version "2.0.0"
}
repositories {
    google(); mavenCentral()
    maven { url = uri("https://artifact.bytedance.com/repository/Volcengine"); content { includeGroupByRegex("com\\.pico\\..*") } }
}

abstract class AarToJar : TransformAction<TransformParameters.None> {
    @get:InputArtifact abstract val input: Provider<FileSystemLocation>
    override fun transform(outputs: TransformOutputs) {
        val f = input.get().asFile
        ZipFile(f).use { z ->
            val e = z.getEntry("classes.jar") ?: return
            val out = outputs.file(f.nameWithoutExtension + ".jar")
            z.getInputStream(e).use { i -> out.outputStream().use { i.copyTo(it) } }
        }
    }
}
val artifactType = Attribute.of("artifactType", String::class.java)
dependencies { registerTransform(AarToJar::class) { from.attribute(artifactType, "aar"); to.attribute(artifactType, "jar") } }

val androidLibs by configurations.creating {
    isCanBeConsumed = false
    attributes {
        attribute(Usage.USAGE_ATTRIBUTE, objects.named(Usage.JAVA_API))
        attribute(Category.CATEGORY_ATTRIBUTE, objects.named(Category.LIBRARY))
        attribute(KotlinPlatformType.attribute, KotlinPlatformType.androidJvm)
        attribute(TargetJvmEnvironment.TARGET_JVM_ENVIRONMENT_ATTRIBUTE, objects.named(TargetJvmEnvironment.ANDROID))
    }
    resolutionStrategy {
        exclude("androidx.compose.ui", "ui"); exclude("androidx.compose.ui", "ui-graphics")
        exclude("androidx.compose.ui", "ui-text"); exclude("androidx.compose.foundation", "foundation")
    }
}
dependencies {
    androidLibs(platform("com.pico.spatial:bom:6.3.4"))
    for (m in listOf("core:core", "foundation:foundation", "ui:foundation", "ui:platform", "ui:design")) androidLibs("com.pico.spatial.$m")
    androidLibs("androidx.core:core-ktx:1.13.0")
    androidLibs("androidx.activity:activity-compose:1.7.0")
    compileOnly("org.robolectric:android-all:15-robolectric-12650502")
    compileOnly(files("../../core/build/libs/core.jar"))
    compileOnly(androidLibs.incoming.artifactView { attributes.attribute(artifactType, "jar"); lenient(true) }.files)
}
sourceSets.main { kotlin.srcDir("../../app/src/main/java") }
